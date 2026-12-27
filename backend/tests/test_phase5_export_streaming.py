from __future__ import annotations

import asyncio
import io

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token
from al_medlit.core import database
from al_medlit.core.database import Base, register_models
from al_medlit.core.storage import LocalObjectStorage, get_object_storage
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.export import service as export_service
from al_medlit.lineage.schemas import CorpusSnapshotCreate, CorpusSnapshotDocumentCreate
from al_medlit.lineage.service import freeze_corpus_snapshot, register_export_artifact
from al_medlit.main import create_app
from al_medlit.project.models import Project
from al_medlit.workspace import capability_service
from al_medlit.workspace import service as workspace_service


def _setup_pooled_export_app(tmp_path, monkeypatch, *, split: str = "train", payload_bytes: bytes):
    register_models()
    engine = create_engine(
        f"sqlite:///{tmp_path}/export_stream.db",
        poolclass=QueuePool,
        pool_size=2,
        max_overflow=1,
        pool_timeout=1,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(database, "SessionLocal", session_factory)

    storage = LocalObjectStorage(tmp_path / "objects")
    with session_factory() as db:
        admin = User(
            username="export-stream-admin",
            password_hash="unused",
            display_name="Admin",
            is_active=True,
        )
        manager = User(
            username="export-stream-manager",
            password_hash="unused",
            display_name="Manager",
            is_active=True,
        )
        trainer = User(
            username="export-stream-trainer",
            password_hash="unused",
            display_name="Trainer",
            is_active=True,
        )
        db.add_all([admin, manager, trainer])
        db.flush()
        workspace = workspace_service.ensure_default_workspace(db)
        workspace_service.add_member(db, workspace.id, admin.id, role="admin")
        workspace_service.add_member(db, workspace.id, manager.id, role="manager")
        workspace_service.add_member(db, workspace.id, trainer.id, role="trainer")
        capability_service.set_capability(
            db,
            workspace.id,
            preset="full",
            overrides=[],
            actor_user_id=admin.id,
        )
        project = Project(
            name="export-stream-project",
            workspace_id=workspace.id,
            annotation_schema={},
            settings={},
        )
        db.add(project)
        db.flush()
        doc_count = 10 if split == "test" else 1
        snapshot_docs = []
        for idx in range(doc_count):
            doc = corpus_service.create_document(
                db,
                DocumentCreate(
                    project_id=project.id,
                    text=f"Doc {idx} sentence one. Sentence two.",
                ),
                commit=False,
            )
            db.flush()
            snapshot_docs.append(
                CorpusSnapshotDocumentCreate(
                    document_id=doc.id,
                    structure_version_id=doc.active_structure_version_id,
                    source_hash=doc.active_structure_version.source_hash,
                    group_key=f"d{idx}",
                )
            )
        snapshot = freeze_corpus_snapshot(
            db,
            storage,
            project_id=project.id,
            actor_user_id=manager.id,
            data=CorpusSnapshotCreate(
                name="export-stream-snapshot",
                documents=snapshot_docs,
            ),
        )
        if split == "test":
            assert any(item.split == "test" for item in snapshot.documents)
        stored = storage.put_stream(
            f"projects/{project.id}/exports/stream-test/data.jsonl",
            io.BytesIO(payload_bytes),
            content_type="application/x-ndjson",
        )
        export = register_export_artifact(
            db,
            project_id=project.id,
            stored=stored,
            format_key="evidence-blocks-v1",
            file_name="stream-export.jsonl",
            row_count=1,
            actor_user_id=manager.id,
            corpus_snapshot_id=snapshot.id,
        )
        project_id = project.id
        export_id = export.id
        expected_checksum = export.artifact.content_hash
        manager_token = create_access_token(str(manager.id))
        trainer_token = create_access_token(str(trainer.id))

    app = create_app()
    app.dependency_overrides[get_object_storage] = lambda: storage
    return {
        "app": app,
        "engine": engine,
        "storage": storage,
        "project_id": project_id,
        "export_id": export_id,
        "expected_checksum": expected_checksum,
        "manager_token": manager_token,
        "trainer_token": trainer_token,
    }


def _http_scope(path: str, token: str) -> dict:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [
            (b"authorization", f"Bearer {token}".encode()),
            (b"host", b"testserver"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 443),
        "scheme": "https",
        "root_path": "",
        "state": {},
    }


def test_paused_export_downloads_do_not_exhaust_db_pool(tmp_path, monkeypatch):
    # Multi-chunk payload (> 1 MiB chunk size) so streaming pauses mid-body.
    payload = b'{"row":1}\n' * 300_000
    env = _setup_pooled_export_app(tmp_path, monkeypatch, split="train", payload_bytes=payload)
    app = env["app"]
    engine = env["engine"]
    project_id = env["project_id"]
    export_id = env["export_id"]
    token = env["manager_token"]

    async def run() -> dict:
        gate = asyncio.Event()
        started = 0
        stream_errors: list[str] = []
        stream_results: list[dict] = []

        async def paused_download() -> None:
            nonlocal started
            paused_once = False
            status_code: int | None = None
            headers: dict[bytes, bytes] = {}
            received_bytes = 0

            async def receive():
                await asyncio.sleep(3600)
                return {"type": "http.disconnect"}

            async def send(message):
                nonlocal started, paused_once, status_code, received_bytes
                if message["type"] == "http.response.start":
                    status_code = message["status"]
                    headers.update(dict(message.get("headers", [])))
                elif message["type"] == "http.response.body":
                    body = message.get("body", b"")
                    received_bytes += len(body)
                    if body and not paused_once:
                        paused_once = True
                        started += 1
                        await gate.wait()

            try:
                await app(_http_scope(f"/api/exports/{export_id}/download", token), receive, send)
            except Exception as exc:
                stream_errors.append(f"{type(exc).__name__}: {exc}")
            else:
                stream_results.append(
                    {
                        "status": status_code,
                        "bytes": received_bytes,
                        "checksum": headers.get(b"x-checksum-sha256", b"").decode(),
                    }
                )

        tasks = [asyncio.create_task(paused_download()) for _ in range(5)]
        for _ in range(100):
            await asyncio.sleep(0.05)
            if started >= 5 or stream_errors:
                break

        checked_out_during_streams = engine.pool.checkedout()

        next_request: dict = {}

        async def receive_empty():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send_next(message):
            if message["type"] == "http.response.start":
                next_request["status"] = message["status"]

        try:
            await app(
                _http_scope(f"/api/projects/{project_id}/exports", token),
                receive_empty,
                send_next,
            )
        except Exception as exc:
            next_request["error"] = f"{type(exc).__name__}: {exc}"

        gate.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        return {
            "started": started,
            "stream_errors": stream_errors,
            "stream_results": stream_results,
            "checked_out_during_streams": checked_out_during_streams,
            "next_request": next_request,
            "checked_out_after": engine.pool.checkedout(),
        }

    try:
        outcome = asyncio.run(run())
    finally:
        engine.dispose()

    assert outcome["stream_errors"] == []
    assert outcome["started"] == 5
    assert outcome["checked_out_during_streams"] == 0
    assert outcome["next_request"] == {"status": 200}
    assert len(outcome["stream_results"]) == 5
    for res in outcome["stream_results"]:
        assert res["status"] == 200
        assert res["bytes"] == len(payload)
        assert res["checksum"] == env["expected_checksum"]
    assert outcome["checked_out_after"] == 0


def test_export_download_releases_db_before_verify_export_and_keeps_split_auth(
    tmp_path, monkeypatch
):
    payload = b'{"row":"test-split"}\n'
    env = _setup_pooled_export_app(tmp_path, monkeypatch, split="test", payload_bytes=payload)
    app = env["app"]
    engine = env["engine"]
    export_id = env["export_id"]
    checked_out_during_verify: list[int] = []
    original_verify = export_service.verify_export

    def spying_verify(storage, export):
        checked_out_during_verify.append(engine.pool.checkedout())
        return original_verify(storage, export)

    monkeypatch.setattr(export_service, "verify_export", spying_verify)

    async def get_download(token: str) -> tuple[int, bytes]:
        status_code = 0
        chunks: list[bytes] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await app(_http_scope(f"/api/exports/{export_id}/download", token), receive, send)
        return status_code, b"".join(chunks)

    try:
        # Trainer is still rejected on test-split exports (403) before verify_export.
        trainer_status, _ = asyncio.run(get_download(env["trainer_token"]))
        assert trainer_status == 403
        assert checked_out_during_verify == []

        # Manager succeeds and holds 0 DB connections while verify_export runs.
        manager_status, manager_body = asyncio.run(get_download(env["manager_token"]))
        assert manager_status == 200
        assert manager_body == payload
        assert checked_out_during_verify == [0]
        assert engine.pool.checkedout() == 0
    finally:
        engine.dispose()
