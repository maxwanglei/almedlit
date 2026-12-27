"""Phase 7A Slice 2 regressions: quota audit/extension/rollback, content-type/path validation,
lazy import streaming, and inference decoder version alignment."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from io import BytesIO

import pydantic
import pytest
from test_base_model_catalog import _project, _safetensors_blob, _upload_data, _upload_sources
from test_model_artifacts import _neural_files, _neural_spec, _workspace_project

from al_medlit.administration.models import AdminAuditEvent
from al_medlit.auth.security import create_access_token
from al_medlit.core.exceptions import ConflictError, ValidationError
from al_medlit.core.storage import object_last_modified
from al_medlit.inference.decoder import DECODER_VERSION
from al_medlit.inference.schemas import InferenceDecoderConfig
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.model_artifacts import service as artifact_service
from al_medlit.model_artifacts.models import (
    ArtifactBlob,
    ArtifactPackage,
    ArtifactStorageReservation,
    BaseModelAsset,
    WorkspaceArtifactQuota,
)
from al_medlit.model_artifacts.schemas import (
    BaseModelImportCreate,
    BaseModelUploadCreate,
    BaseModelUploadFile,
)
from al_medlit.workspace import service as workspace_service


def test_set_workspace_artifact_quota_records_admin_audit_event(db, client):
    user, workspace, _project_row = _workspace_project(db, suffix="quota-audit")
    workspace_service.add_member(db, workspace.id, user.id, role="admin")
    db.commit()

    previous = artifact_quota.workspace_artifact_quota_snapshot(
        db,
        workspace_id=workspace.id,
    )
    artifact_quota.set_workspace_artifact_quota(
        db,
        workspace_id=workspace.id,
        limit_bytes=4096,
        reservation_ttl_seconds=180,
        actor_user_id=user.id,
    )
    # Visible in the same transaction before commit; rolling back drops both.
    staged_events = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.workspace_id == workspace.id,
            AdminAuditEvent.event_type == "workspace.artifact_quota_updated",
        )
        .all()
    )
    assert len(staged_events) == 1
    assert staged_events[0].actor_user_id == user.id
    assert staged_events[0].details["previous_limit_bytes"] == previous.limit_bytes
    assert staged_events[0].details["limit_bytes"] == 4096
    assert (
        staged_events[0].details["previous_reservation_ttl_seconds"]
        == previous.reservation_ttl_seconds
    )
    assert staged_events[0].details["reservation_ttl_seconds"] == 180
    db.rollback()
    assert (
        db.query(AdminAuditEvent)
        .filter(AdminAuditEvent.workspace_id == workspace.id)
        .count()
        == 0
    )

    # Validation failure must not record an audit event.
    with pytest.raises(ValidationError):
        artifact_quota.set_workspace_artifact_quota(
            db,
            workspace_id=workspace.id,
            limit_bytes=-1,
            reservation_ttl_seconds=None,
            actor_user_id=user.id,
        )
    db.rollback()
    assert (
        db.query(AdminAuditEvent)
        .filter(AdminAuditEvent.workspace_id == workspace.id)
        .count()
        == 0
    )

    # HTTP PATCH commits the quota change and audit event together.
    headers = {"Authorization": f"Bearer {create_access_token(str(user.id))}"}
    response = client.patch(
        f"/api/workspaces/{workspace.id}/artifact-quota",
        json={"limit_bytes": 8192, "reservation_ttl_seconds": 240},
        headers=headers,
    )
    assert response.status_code == 200
    events = (
        db.query(AdminAuditEvent)
        .filter(
            AdminAuditEvent.workspace_id == workspace.id,
            AdminAuditEvent.event_type == "workspace.artifact_quota_updated",
        )
        .all()
    )
    assert len(events) == 1
    assert events[0].actor_user_id == user.id
    assert events[0].details["limit_bytes"] == 8192
    assert events[0].details["reservation_ttl_seconds"] == 240


def test_rejected_duplicate_base_model_upload_releases_quota_and_orphan_package(
    db, object_storage
):
    user, project = _project(db, "reject-upload-quota")
    asset = artifact_service.publish_uploaded_base_model(
        db,
        object_storage,
        project_id=project.id,
        data=_upload_data(),
        sources=_upload_sources(),
        actor_user_id=user.id,
    )
    db.commit()

    used_before = (
        db.query(WorkspaceArtifactQuota)
        .filter_by(workspace_id=project.workspace_id)
        .one()
        .used_bytes
    )
    packages_before = db.query(ArtifactPackage).filter_by(project_id=project.id).count()
    live_packages_before = [
        pkg.id
        for pkg in db.query(ArtifactPackage).filter_by(project_id=project.id).all()
        if pkg.retention.archived_at is None
    ]
    assert used_before > 0

    # Same (provider, source_model_id, exact_revision) with different bytes must fail
    # without leaking quota or leaving a live orphan package behind.
    different_sources = _upload_sources()
    different_sources[1] = BytesIO(
        b'{"model_max_length":1024,"tokenizer_class":"TinyTokenizerFast"}'
    )
    with pytest.raises(ConflictError, match="different package bytes"):
        artifact_service.publish_uploaded_base_model(
            db,
            object_storage,
            project_id=project.id,
            data=_upload_data(),
            sources=different_sources,
            actor_user_id=user.id,
        )
    db.rollback()
    db.expire_all()

    snapshot = artifact_quota.workspace_artifact_quota_snapshot(
        db,
        workspace_id=project.workspace_id,
    )
    assert snapshot.used_bytes == used_before
    assert snapshot.reserved_bytes == 0
    assert snapshot.accounting_consistent is True
    assert db.query(BaseModelAsset).filter_by(project_id=project.id).count() == 1
    live_packages_after = [
        pkg.id
        for pkg in db.query(ArtifactPackage).filter_by(project_id=project.id).all()
        if pkg.retention.archived_at is None
    ]
    assert live_packages_after == live_packages_before
    assert db.query(ArtifactPackage).filter_by(project_id=project.id).count() == packages_before

    # Idempotent retry with identical bytes still succeeds.
    repeated = artifact_service.publish_uploaded_base_model(
        db,
        object_storage,
        project_id=project.id,
        data=_upload_data(),
        sources=_upload_sources(),
        actor_user_id=user.id,
    )
    db.commit()
    assert repeated.id == asset.id


def test_rejected_duplicate_base_model_import_releases_quota(db, object_storage):
    user, workspace, project = _workspace_project(db, suffix="reject-import-quota")
    source_a = artifact_service.publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Source A"),
        files=[
            artifact_service.PackageFileUpload(
                "config.json",
                b'{"architectures":["ModelA"],"model_type":"tiny"}',
                role="model_config",
                content_type="application/json",
            ),
            artifact_service.PackageFileUpload(
                "model.safetensors",
                _safetensors_blob({"a.weight": ("F32", [1], b"\x00" * 4)}),
                role="model_weights",
            ),
        ],
        actor_user_id=user.id,
    )
    source_b = artifact_service.publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Source B"),
        files=[
            artifact_service.PackageFileUpload(
                "config.json",
                b'{"architectures":["ModelB"],"model_type":"tiny"}',
                role="model_config",
                content_type="application/json",
            ),
            artifact_service.PackageFileUpload(
                "model.safetensors",
                _safetensors_blob({"b.weight": ("F32", [1], b"\x01" * 4)}),
                role="model_weights",
            ),
        ],
        actor_user_id=user.id,
    )
    db.commit()

    def _import_payload(source_package_id: int) -> BaseModelImportCreate:
        return BaseModelImportCreate(
            source_package_id=source_package_id,
            provider="internal",
            source_model_id="org/imported-model",
            exact_revision="rev-import-conflict",
            display_name="Imported base model",
            model_family="deep_learning",
            model_type="transformer",
            license_name="apache-2.0",
            license_url="https://example.org/license",
            license_terms_sha256="b" * 64,
            access_mode="downloadable",
        )

    artifact_service.import_base_model_from_package(
        db,
        object_storage,
        project_id=project.id,
        data=_import_payload(source_a.id),
        actor_user_id=user.id,
    )
    db.commit()

    used_before = artifact_quota.workspace_artifact_quota_snapshot(
        db,
        workspace_id=workspace.id,
    ).used_bytes
    with pytest.raises(ConflictError, match="different package bytes"):
        artifact_service.import_base_model_from_package(
            db,
            object_storage,
            project_id=project.id,
            data=_import_payload(source_b.id),
            actor_user_id=user.id,
        )
    db.rollback()
    db.expire_all()

    snapshot = artifact_quota.workspace_artifact_quota_snapshot(
        db,
        workspace_id=workspace.id,
    )
    assert snapshot.used_bytes == used_before
    assert snapshot.reserved_bytes == 0
    assert snapshot.accounting_consistent is True


def test_concurrent_registration_conflict_after_publish_reclaims_orphan_package_and_quota(
    db, object_storage, testing_session_factory
):
    """If a concurrent writer registers the exact revision mid-upload (after Phase 1),
    Phase 3 commits the loser's ArtifactPackage and _register_base_model_asset rejects it;
    the orphan package must be archived/purged and its unique quota bytes reclaimed."""
    user, project = _project(db, "race-upload-quota")
    revision = "c" * 40
    raced = False

    class _RaceDuringUploadStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def put_stream(self, *args, **kwargs):
            nonlocal raced
            result = object_storage.put_stream(*args, **kwargs)
            if not raced:
                raced = True
                with testing_session_factory() as other_db:
                    artifact_service.publish_uploaded_base_model(
                        other_db,
                        object_storage,
                        project_id=project.id,
                        data=_upload_data(revision=revision),
                        sources=_upload_sources(),
                        actor_user_id=user.id,
                    )
                    other_db.commit()
            return result

    loser_sources = _upload_sources()
    loser_sources[1] = BytesIO(
        b'{"model_max_length":2048,"tokenizer_class":"TinyTokenizerFast"}'
    )
    loser_unique_bytes = (
        b'{"model_max_length":2048,"tokenizer_class":"TinyTokenizerFast"}'
    )
    with pytest.raises(ConflictError, match="different package bytes"):
        artifact_service.publish_uploaded_base_model(
            db,
            _RaceDuringUploadStorage(),
            project_id=project.id,
            data=_upload_data(revision=revision),
            sources=loser_sources,
            actor_user_id=user.id,
        )
    db.rollback()
    db.expire_all()

    assert raced is True
    assets = db.query(BaseModelAsset).filter_by(project_id=project.id).all()
    assert len(assets) == 1
    winner_package = assets[0].package
    assert winner_package.retention.archived_at is None

    # Every other package created by the rejected call must be archived and purged.
    loser_packages = [
        pkg
        for pkg in db.query(ArtifactPackage).filter_by(project_id=project.id).all()
        if pkg.id != winner_package.id
    ]
    assert len(loser_packages) == 1
    assert loser_packages[0].retention.archived_at is not None
    assert loser_packages[0].retention.purged_at is not None

    # Quota matches only the winner's physical bytes; loser's unique blob was deleted.
    import hashlib

    loser_digest = hashlib.sha256(loser_unique_bytes).hexdigest()
    loser_blob = (
        db.query(ArtifactBlob)
        .filter_by(workspace_id=project.workspace_id, checksum_sha256=loser_digest)
        .one()
    )
    assert loser_blob.status == "purged"
    assert object_last_modified(object_storage, loser_blob.storage_key) is None

    winner_blob_ids = {
        winner_package.manifest_blob_id,
        *(item.blob_id for item in winner_package.files),
    }
    winner_bytes = sum(
        blob.size_bytes
        for blob in db.query(ArtifactBlob)
        .filter(ArtifactBlob.id.in_(winner_blob_ids))
        .all()
    )
    snapshot = artifact_quota.workspace_artifact_quota_snapshot(
        db,
        workspace_id=project.workspace_id,
    )
    assert snapshot.used_bytes == winner_bytes
    assert snapshot.physical_bytes == winner_bytes
    assert snapshot.reserved_bytes == 0
    assert snapshot.accounting_consistent is True


def test_slow_phase2_upload_extends_reservation_past_initial_ttl(db, object_storage):
    user, workspace, project = _workspace_project(db, suffix="slow-upload-ttl")
    artifact_quota.set_workspace_artifact_quota(
        db,
        workspace_id=workspace.id,
        limit_bytes=10_000_000,
        reservation_ttl_seconds=60,
        actor_user_id=user.id,
    )
    db.commit()

    class _AgingUploadStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def put_stream(self, *args, **kwargs):
            stored = object_storage.put_stream(*args, **kwargs)
            # Simulate >60s elapsed while streaming this blob.
            db.query(ArtifactStorageReservation).filter(
                ArtifactStorageReservation.workspace_id == workspace.id,
                ArtifactStorageReservation.status == "active",
            ).update({"expires_at": datetime.now(UTC) - timedelta(seconds=1)})
            db.commit()
            return stored

    # 1. Internal temporary reservation created by Phase 1.
    package = artifact_service.publish_artifact_package(
        db,
        _AgingUploadStorage(),
        project_id=project.id,
        data=_neural_spec(display_name="Slow temp reservation upload"),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    db.commit()
    assert package.readiness == "ready"
    snapshot = artifact_quota.workspace_artifact_quota_snapshot(
        db, workspace_id=workspace.id
    )
    assert snapshot.reserved_bytes == 0
    assert snapshot.used_bytes > 0

    # 2. Caller-provided reservation_id.
    caller_res = artifact_quota.reserve_artifact_bytes(
        db,
        project_id=project.id,
        owner_type="slow_upload_job",
        owner_id=42,
        idempotency_key="slow-caller-res",
        requested_bytes=100_000,
        actor_user_id=user.id,
    )
    db.commit()
    second = artifact_service.publish_artifact_package(
        db,
        _AgingUploadStorage(),
        project_id=project.id,
        data=_neural_spec(display_name="Slow caller reservation upload"),
        files=[
            artifact_service.PackageFileUpload(
                "config.json",
                b'{"model_type":"slow2"}',
                role="model_config",
                content_type="application/json",
            ),
            artifact_service.PackageFileUpload(
                "model.safetensors",
                b"slow-second-model-weights",
                role="model_weights",
            ),
        ],
        actor_user_id=user.id,
        reservation_id=caller_res.id,
    )
    db.commit()
    assert second.readiness == "ready"
    refreshed = db.get(ArtifactStorageReservation, caller_res.id)
    assert refreshed is not None
    assert refreshed.status == "committed"


def test_slow_single_file_stream_heartbeats_reservation_during_put_stream(
    db, object_storage, monkeypatch
):
    user, workspace, project = _workspace_project(db, suffix="heartbeat-stream")
    artifact_quota.set_workspace_artifact_quota(
        db,
        workspace_id=workspace.id,
        limit_bytes=10_000_000,
        reservation_ttl_seconds=60,
        actor_user_id=user.id,
    )
    db.commit()

    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    observed_midstream_extensions: list[bool] = []

    class _ChunkedSlowStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def put_stream(
            self,
            key,
            stream,
            *,
            length=None,
            content_type="application/octet-stream",
            chunk_size=1024 * 1024,
        ):
            buf = bytearray()
            read_count = 0
            while True:
                if read_count == 1:
                    # Pull expires_at into the near past and advance monotonic clock > ttl/2
                    # BEFORE reading the next chunk from the same file.
                    past = datetime.now(UTC) - timedelta(seconds=5)
                    db.query(ArtifactStorageReservation).filter(
                        ArtifactStorageReservation.workspace_id == workspace.id,
                        ArtifactStorageReservation.status == "active",
                    ).update({"expires_at": past})
                    db.commit()
                    clock["now"] += 35.0
                chunk = stream.read(16)
                if not chunk:
                    break
                if read_count == 1:
                    res = (
                        db.query(ArtifactStorageReservation)
                        .filter(
                            ArtifactStorageReservation.workspace_id == workspace.id,
                            ArtifactStorageReservation.status == "active",
                        )
                        .one()
                    )
                    expires = (
                        res.expires_at
                        if res.expires_at.tzinfo is not None
                        else res.expires_at.replace(tzinfo=UTC)
                    )
                    observed_midstream_extensions.append(expires > datetime.now(UTC))
                    db.rollback()
                buf.extend(chunk)
                read_count += 1
            return object_storage.put_stream(
                key,
                BytesIO(bytes(buf)),
                length=length,
                content_type=content_type,
                chunk_size=chunk_size,
            )

    artifact_service.publish_artifact_package(
        db,
        _ChunkedSlowStorage(),
        project_id=project.id,
        data=_neural_spec(display_name="Mid-stream heartbeat upload"),
        files=[
            artifact_service.PackageFileUpload(
                "config.json",
                b'{"model_type":"heartbeat"}',
                role="model_config",
                content_type="application/json",
            ),
            artifact_service.PackageFileUpload(
                "model.safetensors",
                b"0123456789abcdef" * 8,
                role="model_weights",
            ),
        ],
        actor_user_id=user.id,
    )
    db.commit()
    assert observed_midstream_extensions
    assert all(observed_midstream_extensions)


@pytest.mark.parametrize(
    "bad_content_type",
    [
        "application/json; name=\u4e2d",
        "text/plain; charset=utf-8\r\nX-Injected: 1",
        "application/octet-stream\x00",
        "application/json\t",
        "application/json\x7f",
        "   ",
    ],
)
def test_non_ascii_and_control_char_content_types_rejected(
    db, object_storage, bad_content_type
):
    with pytest.raises(pydantic.ValidationError):
        BaseModelUploadFile(
            relative_path="config.json",
            role="model_config",
            content_type=bad_content_type,
        )

    user, _workspace, project = _workspace_project(
        db, suffix=f"bad-ct-{abs(hash(bad_content_type)) % 10000}"
    )
    files = _neural_files()
    files[0] = artifact_service.PackageFileUpload(
        files[0].relative_path,
        files[0].source,
        role=files[0].role,
        content_type=bad_content_type,
    )
    with pytest.raises(ValidationError, match="content"):
        artifact_service.publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(),
            files=files,
            actor_user_id=user.id,
        )

    # Valid printable ASCII content type with parameters remains accepted.
    valid = BaseModelUploadFile(
        relative_path="config.json",
        role="model_config",
        content_type="application/json; charset=utf-8",
    )
    assert valid.content_type == "application/json; charset=utf-8"


@pytest.mark.parametrize(
    "colliding_paths",
    [
        ("a", "a/b"),
        ("a/b", "a"),
        ("nested/dir", "nested/dir/sub/file.bin"),
        ("nested/dir/sub/file.bin", "nested/dir"),
    ],
)
def test_file_and_directory_path_prefix_collision_rejected(
    db, object_storage, colliding_paths
):
    first_path, second_path = colliding_paths
    with pytest.raises(pydantic.ValidationError):
        BaseModelUploadCreate(
            provider="huggingface",
            source_model_id="org/model",
            exact_revision="e" * 40,
            display_name="Collision model",
            model_family="deep_learning",
            model_type="transformer",
            license_name="apache-2.0",
            files=[
                BaseModelUploadFile(relative_path=first_path, role="extra"),
                BaseModelUploadFile(relative_path=second_path, role="extra"),
            ],
        )

    user, _workspace, project = _workspace_project(
        db, suffix=f"collide-{abs(hash(colliding_paths)) % 10000}"
    )
    files = [
        *_neural_files(),
        artifact_service.PackageFileUpload(first_path, b"first", role="extra"),
        artifact_service.PackageFileUpload(second_path, b"second", role="extra"),
    ]
    with pytest.raises(ValidationError, match="conflict"):
        artifact_service.publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(),
            files=files,
            actor_user_id=user.id,
        )

    # Sibling names that merely share a string prefix (not a directory segment) are allowed.
    ok_files = [
        *_neural_files(),
        artifact_service.PackageFileUpload("a", b"first", role="extra"),
        artifact_service.PackageFileUpload("ab", b"second", role="extra"),
        artifact_service.PackageFileUpload("dir/x", b"third", role="extra"),
        artifact_service.PackageFileUpload("dir/xy", b"fourth", role="extra"),
    ]
    pkg = artifact_service.publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Non-colliding prefixes"),
        files=ok_files,
        actor_user_id=user.id,
    )
    db.commit()
    assert len(pkg.files) == len(ok_files)


def test_import_base_model_opens_source_streams_one_at_a_time(db, object_storage):
    user, _workspace, project = _workspace_project(db, suffix="lazy-import-streams")
    source_files = [
        artifact_service.PackageFileUpload(
            "config.json",
            b'{"architectures":["LazyModel"],"model_type":"tiny"}',
            role="model_config",
            content_type="application/json",
        ),
        artifact_service.PackageFileUpload(
            "tokenizer_config.json",
            b'{"model_max_length":512,"tokenizer_class":"TinyTokenizerFast"}',
            role="tokenizer_config",
            content_type="application/json",
        ),
        artifact_service.PackageFileUpload(
            "tokenizer.json",
            b'{"model":{"type":"WordLevel","vocab":{"[UNK]":0}},"version":"1.0"}',
            role="tokenizer",
            content_type="application/json",
        ),
        artifact_service.PackageFileUpload(
            "notes.txt",
            b"extra-file-payload",
            role="metadata",
            content_type="text/plain",
        ),
        artifact_service.PackageFileUpload(
            "model.safetensors",
            _safetensors_blob({"w": ("F32", [1], b"\x00" * 4)}),
            role="model_weights",
        ),
    ]
    source_package = artifact_service.publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Multi-file source"),
        files=source_files,
        actor_user_id=user.id,
    )
    db.commit()

    tracker = {"open": 0, "max_open": 0, "total_opens": 0}

    class _TrackingStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def iter_bytes(self, key: str, *, chunk_size: int = 1024 * 1024):
            inner = object_storage.iter_bytes(key, chunk_size=chunk_size)
            tracker["open"] += 1
            tracker["total_opens"] += 1
            if tracker["open"] > tracker["max_open"]:
                tracker["max_open"] = tracker["open"]

            def _gen():
                try:
                    yield b""
                    yield from inner
                finally:
                    inner.close()
                    tracker["open"] -= 1

            stream = _gen()
            next(stream)
            return stream

    imported = artifact_service.import_base_model_from_package(
        db,
        _TrackingStorage(),
        project_id=project.id,
        data=BaseModelImportCreate(
            source_package_id=source_package.id,
            provider="internal",
            source_model_id="org/lazy-import",
            exact_revision="rev-lazy-1",
            display_name="Lazy imported model",
            model_family="deep_learning",
            model_type="transformer",
            license_name="apache-2.0",
            license_url="https://example.org/license",
            license_terms_sha256="b" * 64,
            access_mode="downloadable",
        ),
        actor_user_id=user.id,
    )
    db.commit()
    assert imported.exact_revision == "rev-lazy-1"
    assert tracker["total_opens"] >= len(source_files)
    assert tracker["max_open"] == 1
    assert tracker["open"] == 0

    # If a stream raises mid-read during staging, the reader closes it and never opens later files.
    fail_tracker = {"open": 0, "opened": 0}
    failing_key = source_package.files[0].blob.storage_key
    call_count = {"n": 0}

    class _FailingSecondPassStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def iter_bytes(self, key: str, *, chunk_size: int = 1024 * 1024):
            call_count["n"] += 1
            # Initial pre-import verification reads manifest + 5 files (6 calls);
            # fail during the staging pass on the first source file.
            if call_count["n"] <= len(source_files) + 1:
                return object_storage.iter_bytes(key, chunk_size=chunk_size)
            inner = object_storage.iter_bytes(key, chunk_size=chunk_size)
            fail_tracker["open"] += 1
            fail_tracker["opened"] += 1

            def _gen():
                try:
                    yield b""
                    if key == failing_key:
                        raise RuntimeError("mid-stream failure")
                    yield from inner
                finally:
                    inner.close()
                    fail_tracker["open"] -= 1

            stream = _gen()
            next(stream)
            return stream

    with pytest.raises(RuntimeError, match="mid-stream failure"):
        artifact_service.import_base_model_from_package(
            db,
            _FailingSecondPassStorage(),
            project_id=project.id,
            data=BaseModelImportCreate(
                source_package_id=source_package.id,
                provider="internal",
                source_model_id="org/lazy-import-fail",
                exact_revision="rev-lazy-fail",
                display_name="Failing lazy import",
                model_family="deep_learning",
                model_type="transformer",
                license_name="apache-2.0",
                license_url="https://example.org/license",
                license_terms_sha256="b" * 64,
                access_mode="downloadable",
            ),
            actor_user_id=user.id,
        )
    assert fail_tracker["open"] == 0
    assert fail_tracker["opened"] == 1


def test_inference_decoder_config_uses_decoder_version():
    cfg = InferenceDecoderConfig()
    assert cfg.version == DECODER_VERSION
    assert cfg.model_dump()["version"] == DECODER_VERSION
    assert InferenceDecoderConfig(version=DECODER_VERSION).version == DECODER_VERSION
    with pytest.raises(pydantic.ValidationError):
        InferenceDecoderConfig(version="evidence-block-decoder-v1")
