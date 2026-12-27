from __future__ import annotations

import io
import json
import re
import struct
from pathlib import Path

import pytest
from starlette.datastructures import UploadFile as StarletteUploadFile

from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token
from al_medlit.core.database import get_db
from al_medlit.model_artifacts import router as model_artifact_router
from al_medlit.project.models import Project
from al_medlit.workspace.models import Workspace, WorkspaceMember

ROOT = Path(__file__).resolve().parents[2]
NGINX_DIR = ROOT / "frontend" / "nginx"
# Exceeds Starlette MultiPartParser.spool_max_size (1 MiB) so any spooled
# multipart upload rolls over to an on-disk temporary file.
_SPOOLED_PAYLOAD_SIZE = 2 * 1024 * 1024


def _safetensors_blob(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    offset = 0
    header = {}
    data = bytearray()
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        data.extend(payload)
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(data)


def _setup_project_and_users(db, *, suffix: str):
    workspace = Workspace(
        name=f"Upload guard workspace {suffix}",
        kind="team",
        capability_preset="full",
    )
    manager = User(
        username=f"upload-guard-manager-{suffix}",
        password_hash="unused",
        display_name="Upload Guard Manager",
    )
    trainer = User(
        username=f"upload-guard-trainer-{suffix}",
        password_hash="unused",
        display_name="Upload Guard Trainer",
    )
    annotator = User(
        username=f"upload-guard-annotator-{suffix}",
        password_hash="unused",
        display_name="Upload Guard Annotator",
    )
    db.add_all([workspace, manager, trainer, annotator])
    db.flush()
    project = Project(
        name=f"Upload guard project {suffix}",
        workspace_id=workspace.id,
        annotation_schema={},
        settings={},
    )
    db.add(project)
    db.add_all(
        [
            WorkspaceMember(
                workspace_id=workspace.id, user_id=manager.id, role="manager"
            ),
            WorkspaceMember(
                workspace_id=workspace.id, user_id=trainer.id, role="trainer"
            ),
            WorkspaceMember(
                workspace_id=workspace.id, user_id=annotator.id, role="annotator"
            ),
        ]
    )
    db.commit()
    return project, {"manager": manager, "trainer": trainer, "annotator": annotator}


def _spy_upload_writes(monkeypatch) -> dict[str, int]:
    seen = {"bytes": 0, "rolled": 0}
    rolled_ids: set[int] = set()
    orig_write = StarletteUploadFile.write

    async def _recording_write(self, data: bytes) -> None:
        seen["bytes"] += len(data)
        await orig_write(self, data)
        if getattr(self.file, "_rolled", False):
            rolled_ids.add(id(self))
            seen["rolled"] = len(rolled_ids)

    monkeypatch.setattr(StarletteUploadFile, "write", _recording_write)
    return seen


def _valid_upload_request():
    metadata = {
        "provider": "internal",
        "source_model_id": "lab/guarded-upload-model",
        "exact_revision": "guarded-upload-rev-1",
        "display_name": "Guarded uploaded model",
        "model_family": "deep_learning",
        "model_type": "transformer",
        "license_name": "apache-2.0",
        "access_mode": "downloadable",
        "package_format": "safetensors",
        "files": [
            {
                "relative_path": "config.json",
                "role": "model_config",
                "content_type": "application/json",
            },
            {
                "relative_path": "tokenizer_config.json",
                "role": "tokenizer_config",
                "content_type": "application/json",
            },
            {
                "relative_path": "tokenizer.json",
                "role": "tokenizer",
                "content_type": "application/json",
            },
            {
                "relative_path": "model.safetensors",
                "role": "model_weights",
            },
        ],
    }
    files = [
        (
            "files",
            (
                "config.json",
                b'{"architectures":["TinyModel"],"model_type":"tiny"}',
                "application/json",
            ),
        ),
        (
            "files",
            (
                "tokenizer_config.json",
                b'{"model_max_length":512,"tokenizer_class":"TinyTokenizerFast"}',
                "application/json",
            ),
        ),
        (
            "files",
            (
                "tokenizer.json",
                b'{"model":{"type":"WordLevel","vocab":{"[UNK]":0}},"version":"1.0"}',
                "application/json",
            ),
        ),
        (
            "files",
            (
                "model.safetensors",
                _safetensors_blob({"encoder.weight": ("F32", [1], b"\x00" * 4)}),
                "application/octet-stream",
            ),
        ),
    ]
    return {"metadata": json.dumps(metadata)}, files


def _chunked_multipart_stream(boundary: str, payload_size: int):
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="metadata"\r\n\r\n'
        "{}\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="files"; filename="model.safetensors"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    yield prefix
    chunk = b"\0" * (256 * 1024)
    remaining = payload_size
    while remaining > 0:
        step = min(remaining, len(chunk))
        yield chunk[:step]
        remaining -= step
    yield f"\r\n--{boundary}--\r\n".encode()


def test_unauthenticated_base_model_upload_rejected_before_spooling(
    db, client, monkeypatch
):
    project, _users = _setup_project_and_users(db, suffix="no-auth")
    seen = _spy_upload_writes(monkeypatch)

    response = client._client.post(
        f"/api/projects/{project.id}/base-models/upload",
        data={"metadata": "{}"},
        files=[
            (
                "files",
                (
                    "model.safetensors",
                    io.BytesIO(b"\0" * _SPOOLED_PAYLOAD_SIZE),
                    "application/octet-stream",
                ),
            )
        ],
    )

    assert response.status_code == 401
    assert seen["bytes"] == 0
    assert seen["rolled"] == 0


@pytest.mark.parametrize("token_kind", ["expired", "invalid"])
def test_invalid_or_expired_token_upload_rejected_before_spooling(
    db, client, monkeypatch, token_kind
):
    project, users = _setup_project_and_users(db, suffix=f"token-{token_kind}")
    seen = _spy_upload_writes(monkeypatch)
    token = (
        create_access_token(users["manager"].id, expires_minutes=-5)
        if token_kind == "expired"
        else "not-a-valid-jwt"
    )

    response = client._client.post(
        f"/api/projects/{project.id}/base-models/upload",
        data={"metadata": "{}"},
        files=[
            (
                "files",
                (
                    "model.safetensors",
                    io.BytesIO(b"\0" * _SPOOLED_PAYLOAD_SIZE),
                    "application/octet-stream",
                ),
            )
        ],
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401
    assert seen["bytes"] == 0
    assert seen["rolled"] == 0


@pytest.mark.parametrize("role", ["annotator", "trainer"])
def test_non_manager_upload_rejected_before_spooling(db, client, monkeypatch, role):
    project, users = _setup_project_and_users(db, suffix=f"role-{role}")
    seen = _spy_upload_writes(monkeypatch)
    token = create_access_token(users[role].id)

    response = client._client.post(
        f"/api/projects/{project.id}/base-models/upload",
        data={"metadata": "{}"},
        files=[
            (
                "files",
                (
                    "model.safetensors",
                    io.BytesIO(b"\0" * _SPOOLED_PAYLOAD_SIZE),
                    "application/octet-stream",
                ),
            )
        ],
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 403
    assert seen["bytes"] == 0
    assert seen["rolled"] == 0


def test_manager_upload_missing_content_length_returns_411_before_spooling(
    db, client, monkeypatch
):
    project, users = _setup_project_and_users(db, suffix="missing-cl")
    seen = _spy_upload_writes(monkeypatch)
    token = create_access_token(users["manager"].id)
    boundary = "upload-guard-missing-cl-boundary"

    response = client._client.post(
        f"/api/projects/{project.id}/base-models/upload",
        content=_chunked_multipart_stream(boundary, _SPOOLED_PAYLOAD_SIZE),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )

    assert response.status_code == 411
    assert seen["bytes"] == 0
    assert seen["rolled"] == 0


@pytest.mark.parametrize("bad_length", ["abc", "-1"])
def test_manager_upload_invalid_content_length_returns_422_before_spooling(
    db, client, monkeypatch, bad_length
):
    project, users = _setup_project_and_users(db, suffix=f"bad-cl-{bad_length}")
    seen = _spy_upload_writes(monkeypatch)
    token = create_access_token(users["manager"].id)
    boundary = "upload-guard-bad-cl-boundary"
    body = b"".join(_chunked_multipart_stream(boundary, _SPOOLED_PAYLOAD_SIZE))

    response = client._client.post(
        f"/api/projects/{project.id}/base-models/upload",
        content=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": bad_length,
        },
    )

    assert response.status_code == 422
    assert seen["bytes"] == 0
    assert seen["rolled"] == 0


def test_manager_upload_exceeding_max_bytes_returns_413_before_spooling(
    db, client, monkeypatch
):
    project, users = _setup_project_and_users(db, suffix="oversize")
    seen = _spy_upload_writes(monkeypatch)
    monkeypatch.setattr(model_artifact_router, "MAX_BASE_MODEL_UPLOAD_BYTES", 1024)
    token = create_access_token(users["manager"].id)

    response = client._client.post(
        f"/api/projects/{project.id}/base-models/upload",
        data={"metadata": "{}"},
        files=[
            (
                "files",
                (
                    "model.safetensors",
                    io.BytesIO(b"\0" * _SPOOLED_PAYLOAD_SIZE),
                    "application/octet-stream",
                ),
            )
        ],
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 413
    assert seen["bytes"] == 0
    assert seen["rolled"] == 0


def test_valid_manager_upload_succeeds_and_releases_db_transaction_during_body_io(
    db, client, monkeypatch
):
    project, users = _setup_project_and_users(db, suffix="valid-manager")
    token = create_access_token(users["manager"].id)
    app = client._client.app
    original_override = app.dependency_overrides[get_db]
    active_sessions = []
    tx_states_during_write: list[bool | None] = []

    def tracked_get_db():
        for session in original_override():
            active_sessions.append(session)
            yield session

    orig_write = StarletteUploadFile.write

    async def _recording_write(self, data: bytes) -> None:
        tx_states_during_write.append(
            active_sessions[-1].in_transaction() if active_sessions else None
        )
        await orig_write(self, data)

    monkeypatch.setattr(StarletteUploadFile, "write", _recording_write)
    app.dependency_overrides[get_db] = tracked_get_db
    try:
        data, files = _valid_upload_request()
        response = client._client.post(
            f"/api/projects/{project.id}/base-models/upload",
            data=data,
            files=files,
            headers={"Authorization": f"Bearer {token}"},
        )
    finally:
        app.dependency_overrides[get_db] = original_override

    assert response.status_code == 201, response.text
    assert response.json()["exact_revision"] == "guarded-upload-rev-1"
    assert tx_states_during_write
    assert all(in_tx is False for in_tx in tx_states_during_write)


def test_manager_upload_missing_metadata_closes_opened_files(db, client, monkeypatch):
    project, users = _setup_project_and_users(db, suffix="missing-metadata")
    token = create_access_token(users["manager"].id)
    opened_files: list[StarletteUploadFile] = []
    orig_write = StarletteUploadFile.write

    async def _recording_write(self, data: bytes) -> None:
        if self not in opened_files:
            opened_files.append(self)
        await orig_write(self, data)

    monkeypatch.setattr(StarletteUploadFile, "write", _recording_write)

    response = client._client.post(
        f"/api/projects/{project.id}/base-models/upload",
        files=[
            (
                "files",
                (
                    "model.safetensors",
                    io.BytesIO(b"small-file"),
                    "application/octet-stream",
                ),
            )
        ],
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 422
    assert opened_files
    assert all(item.file.closed for item in opened_files)


def test_openapi_documents_base_model_upload_multipart_request_body(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    document = response.json()
    operation = document["paths"]["/api/projects/{project_id}/base-models/upload"][
        "post"
    ]
    request_body = operation["requestBody"]
    assert request_body["required"] is True
    schema = request_body["content"]["multipart/form-data"]["schema"]
    if "$ref" in schema:
        schema_name = schema["$ref"].removeprefix("#/components/schemas/")
        schema = document["components"]["schemas"][schema_name]

    assert schema["type"] == "object"
    assert schema["required"] == ["metadata", "files"]
    assert schema["properties"]["metadata"]["type"] == "string"
    assert schema["properties"]["files"]["type"] == "array"


def test_nginx_templates_enforce_upload_rate_and_connection_limits():
    rate_limit = (NGINX_DIR / "rate-limit.conf.template").read_text()
    default_conf = (NGINX_DIR / "default.conf.template").read_text()

    req_zone = re.search(
        r"limit_req_zone\s+\$binary_remote_addr\s+zone=(\w+):10m\s+rate=[^;]+;",
        rate_limit,
    )
    assert req_zone is not None
    upload_req_zone = re.search(
        r"limit_req_zone\s+\$binary_remote_addr\s+zone=(al_medlit_upload_\w+):10m\s+rate=[^;]+;",
        rate_limit,
    )
    assert upload_req_zone is not None, "Missing upload limit_req_zone"
    upload_conn_zone = re.search(
        r"limit_conn_zone\s+\$binary_remote_addr\s+zone=(al_medlit_upload_\w+):10m;",
        rate_limit,
    )
    assert upload_conn_zone is not None, "Missing upload limit_conn_zone"

    upload_location = re.search(
        r"location\s+~\s+\^/api/projects/\[0-9\]\+/base-models/upload/\?\$\s*\{(.*?)\n    \}",
        default_conf,
        re.DOTALL,
    )
    assert upload_location is not None, "Missing base-models/upload nginx location"
    block = upload_location.group(1)

    req_zone_name = upload_req_zone.group(1)
    conn_zone_name = upload_conn_zone.group(1)
    assert re.search(
        rf"limit_req\s+zone={re.escape(req_zone_name)}\s+burst=\d+\s+nodelay;",
        block,
    )
    assert "limit_req_status 429;" in block
    assert re.search(rf"limit_conn\s+{re.escape(conn_zone_name)}\s+\d+;", block)
    assert "limit_conn_status 429;" in block
