"""Phase 5 regressions: streaming, GC resilience, blockers, lock order, and router locks."""

from __future__ import annotations

import asyncio
import io
import json
import re
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool
from starlette.datastructures import UploadFile as StarletteUploadFile
from test_base_model_catalog import _upload_data, _upload_sources
from test_model_artifacts import _neural_files, _neural_spec, _workspace_project

from al_medlit.auth.security import create_access_token
from al_medlit.core import database
from al_medlit.core.database import Base, register_models
from al_medlit.core.exceptions import ConflictError, ForbiddenError
from al_medlit.core.storage import (
    LocalObjectStorage,
    ObjectStorageError,
    get_object_storage,
    object_last_modified,
)
from al_medlit.lineage.models import AnnotationSet, CorpusSnapshot
from al_medlit.lineage.service import register_stored_artifact
from al_medlit.main import create_app
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.model_artifacts import router as artifact_router
from al_medlit.model_artifacts import schemas as artifact_schemas
from al_medlit.model_artifacts import service as artifact_service
from al_medlit.model_artifacts.models import (
    ArtifactBlob,
    ArtifactPackage,
    ArtifactPackageRetention,
    ArtifactStorageReservation,
    WorkspaceArtifactQuota,
)
from al_medlit.storage_reclaim import service as storage_reclaim_service
from al_medlit.training.models import (
    ComputeProfile,
    ModelCheckpoint,
    TrainingExperiment,
    TrainingJob,
    TrainingJobArtifact,
)
from al_medlit.workflow import models as workflow_models
from al_medlit.workspace import capability_service
from al_medlit.workspace import service as workspace_service
from al_medlit.workspace.models import WorkspaceMember


class _LockAndIoTracer:
    """Tracks SQLAlchemy FOR UPDATE locks, commits/rollbacks, and storage I/O."""

    def __init__(self, db) -> None:
        self.db = db
        self.events: list[str] = []
        self.lock_sqls: list[str] = []
        self.active_locks: set[str] = set()
        self.locks_during_io: list[tuple[str, set[str], bool]] = []

        @event.listens_for(db, "do_orm_execute")
        def _on_execute(execute_state) -> None:
            try:
                sql = str(
                    execute_state.statement.compile(dialect=postgresql.dialect())
                )
            except Exception:
                return
            if "FOR UPDATE" in sql or "FOR SHARE" in sql:
                match = re.search(r"FROM (\w+)", sql)
                table = match.group(1) if match else "unknown"
                self.events.append(f"LOCK {table}")
                self.lock_sqls.append(sql)
                self.active_locks.add(table)

        @event.listens_for(db, "after_commit")
        def _on_commit(_session) -> None:
            self.events.append("COMMIT")
            self.active_locks.clear()

        @event.listens_for(db, "after_rollback")
        def _on_rollback(_session) -> None:
            self.events.append("ROLLBACK")
            self.active_locks.clear()

    def record_io(self, name: str, first_arg: object = None) -> None:
        self.events.append(f"IO {name}")
        self.locks_during_io.append(
            (name, first_arg, set(self.active_locks), self.db.in_transaction())
        )


class _StorageSpy:
    def __init__(self, inner, tracer: _LockAndIoTracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def __getattr__(self, name: str):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def _wrapped(*args, **kwargs):
            self._tracer.record_io(name, args[0] if args else None)
            return attr(*args, **kwargs)

        return _wrapped


def test_artifact_package_download_releases_db_connection_before_streaming(
    tmp_path, monkeypatch
):
    register_models()
    engine = create_engine(
        f"sqlite:///{tmp_path}/pool-download.db",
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
    db = session_factory()
    try:
        user, workspace, project = _workspace_project(db, suffix="pool-stream")
        workspace_service.add_member(db, workspace.id, user.id, role="admin")
        capability_service.set_capability(
            db, workspace.id, preset="full", overrides=[], actor_user_id=user.id
        )
        db.commit()
        payload = b"w" * (4 * 1024 * 1024)
        package = artifact_service.publish_artifact_package(
            db,
            storage,
            project_id=project.id,
            data=_neural_spec(display_name="Streamed weights"),
            files=[
                artifact_service.PackageFileUpload(
                    "config.json",
                    b"{}",
                    role="model_config",
                    content_type="application/json",
                ),
                artifact_service.PackageFileUpload(
                    "model.safetensors",
                    payload,
                    role="model_weights",
                ),
            ],
            actor_user_id=user.id,
        )
        db.commit()
        file_id = next(
            item.id
            for item in package.files
            if item.relative_path == "model.safetensors"
        )
        package_id = package.id
        project_id = project.id
        token = create_access_token(str(user.id))
    finally:
        db.close()

    app = create_app()
    app.dependency_overrides[get_object_storage] = lambda: storage
    base_headers = [
        (b"authorization", f"Bearer {token}".encode()),
        (b"host", b"testserver"),
    ]

    def _scope(path: str, extra_headers: list[tuple[bytes, bytes]] = ()):
        return {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "GET",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [*base_headers, *extra_headers],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 443),
            "scheme": "https",
            "root_path": "",
            "state": {},
        }

    async def _exercise():
        gate = asyncio.Event()
        paused_count = 0
        received_sizes: list[int] = []

        async def _slow_download():
            nonlocal paused_count
            total_bytes = 0
            paused = False

            async def _receive():
                await asyncio.sleep(3600)

            async def _send(message):
                nonlocal paused_count, total_bytes, paused
                if message["type"] == "http.response.body":
                    chunk = message.get("body", b"")
                    total_bytes += len(chunk)
                    if chunk and not paused:
                        paused = True
                        paused_count += 1
                        await gate.wait()

            await app(
                _scope(f"/api/artifact-packages/{package_id}/files/{file_id}/download"),
                _receive,
                _send,
            )
            received_sizes.append(total_bytes)

        tasks = [asyncio.create_task(_slow_download()) for _ in range(6)]
        try:
            for _ in range(200):
                if paused_count >= 6:
                    break
                await asyncio.sleep(0.02)
            assert paused_count == 6
            # All 6 downloads exceed pool_size+max_overflow (3) yet hold 0 DB connections.
            assert engine.pool.checkedout() == 0

            status_box: dict[str, int] = {}

            async def _req_receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def _req_send(message):
                if message["type"] == "http.response.start":
                    status_box["status"] = message["status"]

            await app(
                _scope(f"/api/projects/{project_id}/artifact-packages"),
                _req_receive,
                _req_send,
            )
            assert status_box.get("status") == 200

            range_box: dict[str, object] = {"body": bytearray()}

            async def _range_send(message):
                if message["type"] == "http.response.start":
                    range_box["status"] = message["status"]
                elif message["type"] == "http.response.body":
                    range_box["body"].extend(message.get("body", b""))

            await app(
                _scope(
                    f"/api/artifact-packages/{package_id}/files/{file_id}/download",
                    extra_headers=[(b"range", b"bytes=0-1023")],
                ),
                _req_receive,
                _range_send,
            )
            assert range_box.get("status") == 206
            assert len(range_box["body"]) == 1024
        finally:
            gate.set()
            await asyncio.gather(*tasks, return_exceptions=True)

        assert received_sizes == [len(payload)] * 6
        assert engine.pool.checkedout() == 0

    try:
        asyncio.run(_exercise())
    finally:
        engine.dispose()


def test_garbage_collect_artifact_blobs_skips_undeletable_blob_and_reclaims_others(
    db, object_storage
):
    user_a, ws_a, proj_a = _workspace_project(db, suffix="gc-resilient-a")
    user_b, ws_b, proj_b = _workspace_project(db, suffix="gc-resilient-b")
    now = datetime.now(UTC)

    pkgs_a = []
    for i in range(2):
        pkg = artifact_service.publish_artifact_package(
            db,
            object_storage,
            project_id=proj_a.id,
            data=_neural_spec(display_name=f"ws-a-pkg-{i}"),
            files=[
                artifact_service.PackageFileUpload(
                    "config.json",
                    json.dumps({"i": i}).encode(),
                    role="model_config",
                    content_type="application/json",
                ),
                artifact_service.PackageFileUpload(
                    "model.safetensors",
                    f"weights-a-{i}".encode() * 64,
                    role="model_weights",
                ),
            ],
            actor_user_id=user_a.id,
        )
        pkgs_a.append(pkg)
    pkg_b = artifact_service.publish_artifact_package(
        db,
        object_storage,
        project_id=proj_b.id,
        data=_neural_spec(display_name="ws-b-pkg"),
        files=[
            artifact_service.PackageFileUpload(
                "config.json",
                b'{"ws": "b"}',
                role="model_config",
                content_type="application/json",
            ),
            artifact_service.PackageFileUpload(
                "model.safetensors",
                b"weights-b" * 64,
                role="model_weights",
            ),
        ],
        actor_user_id=user_b.id,
    )
    db.commit()

    for user, pkg in ((user_a, pkgs_a[0]), (user_a, pkgs_a[1]), (user_b, pkg_b)):
        artifact_service.request_artifact_package_archive(
            db,
            package=pkg,
            actor_user_id=user.id,
            reason="cleanup",
            now=now - timedelta(days=9),
        )
        artifact_service.approve_artifact_package_purge(
            db,
            package=pkg,
            actor_user_id=user.id,
            reason="cleanup",
            now=now,
        )
    db.commit()

    ws_a_blobs = (
        db.query(ArtifactBlob)
        .filter(ArtifactBlob.workspace_id == ws_a.id)
        .order_by(ArtifactBlob.id)
        .all()
    )
    locked_blob = ws_a_blobs[1]
    error_blob = ws_a_blobs[2]
    locked_keys = {
        locked_blob.storage_key: PermissionError("object locked"),
        error_blob.storage_key: ObjectStorageError("backend rejected delete"),
    }

    class _PartiallyUndeletableStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def delete(self, key: str) -> None:
            if key in locked_keys:
                raise locked_keys[key]
            object_storage.delete(key)

    result = artifact_service.garbage_collect_artifact_blobs(
        db, _PartiallyUndeletableStorage()
    )
    db.commit()
    db.expire_all()

    all_blobs = db.query(ArtifactBlob).order_by(ArtifactBlob.id).all()
    assert result.deleted_blob_count == len(all_blobs) - 2

    for blob in all_blobs:
        if blob.id in {locked_blob.id, error_blob.id}:
            assert blob.status == "ready"
            assert object_last_modified(object_storage, blob.storage_key) is not None
        else:
            assert blob.status == "purged"
            assert object_last_modified(object_storage, blob.storage_key) is None

    quota_a = (
        db.query(WorkspaceArtifactQuota)
        .filter_by(workspace_id=ws_a.id)
        .one()
    )
    quota_b = (
        db.query(WorkspaceArtifactQuota)
        .filter_by(workspace_id=ws_b.id)
        .one()
    )
    assert quota_a.used_bytes == locked_blob.size_bytes + error_blob.size_bytes
    assert quota_b.used_bytes == 0

    # Once storage unlocks those objects, a subsequent GC pass cleans them up.
    retry_result = artifact_service.garbage_collect_artifact_blobs(db, object_storage)
    db.commit()
    assert retry_result.deleted_blob_count == 2
    assert (
        db.query(WorkspaceArtifactQuota)
        .filter_by(workspace_id=ws_a.id)
        .one()
        .used_bytes
        == 0
    )


def test_sweep_unregistered_and_purged_payloads_skip_undeletable_objects(
    db, object_storage
):
    user, workspace, project = _workspace_project(db, suffix="sweep-resilient")
    orphan_bad = f"{artifact_service.workspace_blob_prefix(workspace.id)}/aa/{'1' * 64}"
    orphan_ok = f"{artifact_service.workspace_blob_prefix(workspace.id)}/bb/{'2' * 64}"
    preflight_bad = "runtime-preflight/bad-probe.txt"
    preflight_ok = "runtime-preflight/ok-probe.txt"
    for key in (orphan_bad, orphan_ok, preflight_bad, preflight_ok):
        object_storage.put_bytes(key, b"stale")

    # Create two legacy checkpoints that are archived and purged.
    now = datetime.now(UTC)
    legacy_keys = []
    retentions = []
    for idx in range(2):
        key = f"projects/{project.id}/legacy/checkpoint-{idx}.zip"
        payload = f"legacy-zip-{idx}".encode()
        stored = object_storage.put_stream(
            key,
            io.BytesIO(payload),
            length=len(payload),
            content_type="application/zip",
        )
        lineage = register_stored_artifact(
            db,
            project_id=project.id,
            artifact_type="model_checkpoint",
            stored=stored,
            manifest={"legacy": idx},
            created_by_user_id=user.id,
        )
        cp = ModelCheckpoint(
            project_id=project.id,
            artifact_id=lineage.id,
            model_type="sklearn_tfidf",
            training_mode="supervised",
            max_context_tokens=512,
            readiness="legacy_unverified",
        )
        db.add(cp)
        db.flush()
        legacy_keys.append(key)
    db.commit()

    artifact_service.migrate_legacy_checkpoints(
        db, object_storage, project_id=project.id, actor_user_id=user.id
    )
    db.commit()
    checkpoints = (
        db.query(ModelCheckpoint)
        .filter_by(project_id=project.id)
        .order_by(ModelCheckpoint.id)
        .all()
    )
    for cp in checkpoints:
        pkg = db.get(ArtifactPackage, cp.package_id)
        assert pkg is not None
        artifact_service.request_artifact_package_archive(
            db,
            package=pkg,
            actor_user_id=user.id,
            reason="retire legacy",
            now=now - timedelta(days=9),
        )
        ret = artifact_service.approve_artifact_package_purge(
            db,
            package=pkg,
            actor_user_id=user.id,
            reason="purge legacy",
            now=now,
        )
        retentions.append(ret.id)
    db.commit()

    blocked_keys = {orphan_bad, preflight_bad, legacy_keys[0]}

    class _PartiallyUndeletableStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def delete(self, key: str) -> None:
            if key in blocked_keys:
                raise PermissionError(f"locked: {key}")
            object_storage.delete(key)

    swept = artifact_service.sweep_unregistered_artifact_objects(
        db,
        _PartiallyUndeletableStorage(),
        now=now + timedelta(days=2),
        commit_batches=True,
    )
    assert swept == 2
    assert object_last_modified(object_storage, orphan_bad) is not None
    assert object_last_modified(object_storage, orphan_ok) is None
    assert object_last_modified(object_storage, preflight_bad) is not None
    assert object_last_modified(object_storage, preflight_ok) is None

    payload_res = artifact_service.garbage_collect_purged_package_payloads(
        db, _PartiallyUndeletableStorage(), workspace_id=workspace.id
    )
    db.commit()
    db.expire_all()

    first_ret = db.get(ArtifactPackageRetention, retentions[0])
    second_ret = db.get(ArtifactPackageRetention, retentions[1])
    assert first_ret is not None and second_ret is not None
    assert first_ret.payload_gc_processed_at is None
    assert second_ret.payload_gc_processed_at is not None
    assert payload_res.processed_package_count == 1
    assert object_last_modified(object_storage, legacy_keys[0]) is not None
    assert object_last_modified(object_storage, legacy_keys[1]) is None

    # Retrying after unlock finishes the first retention cleanly.
    retry_payload_res = artifact_service.garbage_collect_purged_package_payloads(
        db, object_storage, workspace_id=workspace.id
    )
    db.commit()
    db.expire_all()
    assert retry_payload_res.processed_package_count == 1
    assert (
        db.get(ArtifactPackageRetention, retentions[0]).payload_gc_processed_at
        is not None
    )
    assert object_last_modified(object_storage, legacy_keys[0]) is None


def test_package_retention_blockers_cover_all_live_fk_references(db, object_storage):
    user, workspace, project = _workspace_project(db, suffix="fk-blockers")
    db.commit()

    def _new_pkg(label: str) -> ArtifactPackage:
        pkg = artifact_service.publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(display_name=label),
            files=[
                artifact_service.PackageFileUpload(
                    "config.json",
                    json.dumps({"label": label}).encode(),
                    role="model_config",
                    content_type="application/json",
                ),
                artifact_service.PackageFileUpload(
                    "model.safetensors",
                    f"weights-{label}".encode() * 16,
                    role="model_weights",
                ),
            ],
            actor_user_id=user.id,
        )
        db.commit()
        return pkg

    # Shared workflow scaffolding
    task_def = workflow_models.TaskDefinition(
        project_id=project.id, key="cls-task", name="Classification"
    )
    dataset = workflow_models.Dataset(
        project_id=project.id, name="ds", source_type="upload"
    )
    reg_model = workflow_models.RegisteredModel(
        project_id=project.id, name="Model 1"
    )
    recipe = workflow_models.TrainingRecipe(
        project_id=project.id, key="rec-1", name="Recipe 1"
    )
    env = workflow_models.ExecutionEnvironment(
        project_id=project.id, name="env-1", environment_class="classical_cpu"
    )
    policy = workflow_models.StoragePolicy(
        project_id=project.id,
        name="pol-1",
        artifact_prefix=f"workspaces/{workspace.id}/blobs",
    )
    db.add_all([task_def, dataset, reg_model, recipe, env, policy])
    db.flush()

    task_ver = workflow_models.TaskVersion(
        project_id=project.id,
        task_definition_id=task_def.id,
        version_number=1,
        task_kind="text_classification",
        content_hash="1" * 64,
    )
    recipe_ver = workflow_models.TrainingRecipeVersion(
        project_id=project.id,
        training_recipe_id=recipe.id,
        version_number=1,
        trainer_plugin_key="sklearn_tfidf",
        trainer_plugin_version="1.0",
        environment_class="classical_cpu",
        content_hash="2" * 64,
    )
    db.add_all([task_ver, recipe_ver])
    db.flush()

    # 1. DatasetVersion.artifact_package_id
    pkg_dataset = _new_pkg("dataset-pkg")
    ds_ver = workflow_models.DatasetVersion(
        project_id=project.id,
        dataset_id=dataset.id,
        version_number=1,
        source_revision="rev-1",
        source_format="jsonl",
        content_hash="3" * 64,
        artifact_package_id=pkg_dataset.id,
    )
    db.add(ds_ver)
    db.flush()

    # 2. LabelSetVersion.artifact_package_id
    pkg_label_set = _new_pkg("label-set-pkg")
    label_ver = workflow_models.LabelSetVersion(
        project_id=project.id,
        dataset_version_id=ds_ver.id,
        task_version_id=task_ver.id,
        name="ls-1",
        version_number=1,
        source_kind="import",
        content_hash="4" * 64,
        artifact_package_id=pkg_label_set.id,
    )
    db.add(label_ver)
    db.flush()

    # 3. TrainingDatasetVersion.artifact_package_id
    pkg_train_ds = _new_pkg("train-ds-pkg")
    split_map = workflow_models.SplitMap(
        project_id=project.id,
        dataset_version_id=ds_ver.id,
        name="split-1",
        strategy="explicit",
        content_hash="5" * 64,
    )
    db.add(split_map)
    db.flush()
    train_ds_ver = workflow_models.TrainingDatasetVersion(
        project_id=project.id,
        name="tds-1",
        version_number=1,
        dataset_version_id=ds_ver.id,
        task_version_id=task_ver.id,
        split_map_id=split_map.id,
        content_hash="6" * 64,
        artifact_package_id=pkg_train_ds.id,
    )
    db.add(train_ds_ver)
    db.flush()

    # 4. FeedbackSetVersion.artifact_package_id
    pkg_feedback = _new_pkg("feedback-pkg")
    fb_run = workflow_models.FeedbackRun(
        project_id=project.id,
        dataset_version_id=ds_ver.id,
        task_version_id=task_ver.id,
        producer_type="rule",
    )
    db.add(fb_run)
    db.flush()
    fb_ver = workflow_models.FeedbackSetVersion(
        project_id=project.id,
        feedback_run_id=fb_run.id,
        dataset_version_id=ds_ver.id,
        task_version_id=task_ver.id,
        version_number=1,
        content_hash="7" * 64,
        artifact_package_id=pkg_feedback.id,
    )
    db.add(fb_ver)
    db.flush()

    # 5. ModelVersion.checkpoint_package_id
    pkg_model_ver = _new_pkg("model-version-pkg")
    model_ver = workflow_models.ModelVersion(
        project_id=project.id,
        registered_model_id=reg_model.id,
        version_number=1,
        task_version_id=task_ver.id,
        family="classical_ml",
        framework="sklearn",
        training_method="full",
        recipe_key="rec-1",
        recipe_version="1",
        runtime_digest="8" * 64,
        code_digest="9" * 64,
        checkpoint_package_id=pkg_model_ver.id,
        content_hash="a" * 64,
    )
    db.add(model_ver)
    db.flush()

    # 6. ModelEvaluation.artifact_package_id
    pkg_eval = _new_pkg("model-eval-pkg")
    train_run = workflow_models.TrainingRun(
        project_id=project.id,
        registered_model_id=reg_model.id,
        task_version_id=task_ver.id,
        training_dataset_version_id=train_ds_ver.id,
        recipe_version_id=recipe_ver.id,
        environment_id=env.id,
        storage_policy_id=policy.id,
        idempotency_key="fk-blockers-run-1",
        launch_hash="b" * 64,
    )
    db.add(train_run)
    db.flush()
    model_eval = workflow_models.ModelEvaluation(
        project_id=project.id,
        training_run_id=train_run.id,
        model_version_id=model_ver.id,
        task_version_id=task_ver.id,
        training_dataset_version_id=train_ds_ver.id,
        dataset_version_id=ds_ver.id,
        split_map_id=split_map.id,
        artifact_package_id=pkg_eval.id,
        split_name="test",
        status="succeeded",
        row_count=1,
        runtime_digest="d" * 64,
        code_digest="e" * 64,
        content_hash="c" * 64,
    )
    db.add(model_eval)
    db.flush()

    # 7. TrainingJobArtifact.package_id
    pkg_tja = _new_pkg("training-job-artifact-pkg")
    snap_stored = object_storage.put_stream(
        f"projects/{project.id}/lineage/snap.json",
        io.BytesIO(b"{}"),
        length=2,
        content_type="application/json",
    )
    snap_art = register_stored_artifact(
        db,
        project_id=project.id,
        artifact_type="corpus_snapshot",
        stored=snap_stored,
        manifest={},
        created_by_user_id=user.id,
    )
    snapshot = CorpusSnapshot(
        project_id=project.id,
        artifact_id=snap_art.id,
        name="snap-1",
        document_count=0,
    )
    db.add(snapshot)
    db.flush()
    ann_stored = object_storage.put_stream(
        f"projects/{project.id}/lineage/ann.json",
        io.BytesIO(b"{}"),
        length=2,
        content_type="application/json",
    )
    ann_art = register_stored_artifact(
        db,
        project_id=project.id,
        artifact_type="annotation_set",
        stored=ann_stored,
        manifest={},
        created_by_user_id=user.id,
    )
    ann_set = AnnotationSet(
        project_id=project.id,
        artifact_id=ann_art.id,
        corpus_snapshot_id=snapshot.id,
        name="ann-1",
        block_count=0,
        reviewed_region_count=0,
    )
    compute_profile = ComputeProfile(
        project_id=project.id,
        name="local-cpu",
        backend="local",
    )
    db.add_all([ann_set, compute_profile])
    db.flush()
    experiment = TrainingExperiment(
        project_id=project.id,
        annotation_set_id=ann_set.id,
        compute_profile_id=compute_profile.id,
        name="exp-1",
        model_type="sklearn_tfidf",
        mode="supervised",
        idempotency_key="exp-1-key",
    )
    db.add(experiment)
    db.flush()
    job = TrainingJob(
        experiment_id=experiment.id,
        compute_profile_id=compute_profile.id,
        idempotency_key="job-1-key",
    )
    db.add(job)
    db.flush()
    db.add(
        TrainingJobArtifact(
            training_job_id=job.id,
            role="checkpoint",
            package_id=pkg_tja.id,
        )
    )
    db.flush()

    # 8. Active ArtifactStorageReservation.artifact_package_id
    pkg_res = _new_pkg("active-reservation-pkg")
    reservation = ArtifactStorageReservation(
        workspace_id=workspace.id,
        project_id=project.id,
        owner_type="training_run",
        owner_id=train_run.id,
        idempotency_key="active-res-test",
        reserved_bytes=1024,
        status="active",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        artifact_package_id=pkg_res.id,
    )
    db.add(reservation)
    db.commit()

    protected_cases = [
        (pkg_dataset, "dataset version"),
        (pkg_label_set, "label set version"),
        (pkg_train_ds, "training dataset version"),
        (pkg_feedback, "feedback set version"),
        (pkg_model_ver, "registered model version"),
        (pkg_eval, "model evaluation"),
        (pkg_tja, "training job artifact"),
        (pkg_res, "active storage reservation"),
    ]
    for pkg, expected_reason in protected_cases:
        with pytest.raises(ConflictError, match=expected_reason):
            artifact_service.request_artifact_package_archive(
                db,
                package=pkg,
                actor_user_id=user.id,
                reason="attempt archive",
            )
        db.rollback()

    # Releasing the storage reservation unblocks archiving that package.
    db.get(ArtifactStorageReservation, reservation.id).status = "released"
    db.commit()
    archived = artifact_service.request_artifact_package_archive(
        db,
        package=pkg_res,
        actor_user_id=user.id,
        reason="released reservation archive",
    )
    db.commit()
    assert archived.archived_at is not None


def test_sweep_unregistered_uses_canonical_quota_before_blob_lock_order(
    db, object_storage
):
    user, workspace, project = _workspace_project(db, suffix="lock-order")
    artifact_service.publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="live-pkg"),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    db.commit()

    orphan_key = f"{artifact_service.workspace_blob_prefix(workspace.id)}/zz/{'f' * 64}"
    object_storage.put_bytes(orphan_key, b"orphan-bytes")

    # Verify lock_blobs=False takes no locks and lock_blobs=True orders by artifact_blobs.id.
    tracer = _LockAndIoTracer(db)
    blob = db.query(ArtifactBlob).first()
    assert blob is not None
    assert (
        storage_reclaim_service.storage_key_is_referenced(
            db, blob.storage_key, include_purged_blobs=False, lock_blobs=False
        )
        is True
    )
    assert tracer.events == []
    db.rollback()
    tracer.events.clear()
    tracer.lock_sqls.clear()

    assert (
        storage_reclaim_service.storage_key_is_referenced(
            db, blob.storage_key, include_purged_blobs=False, lock_blobs=True
        )
        is True
    )
    assert tracer.events == ["LOCK artifact_blobs"]
    assert "ORDER BY artifact_blobs.id" in tracer.lock_sqls[0]
    db.rollback()

    # Now trace full sweep_unregistered_artifact_objects.
    tracer.events.clear()
    tracer.lock_sqls.clear()
    tracer.locks_during_io.clear()
    spy = _StorageSpy(object_storage, tracer)

    reclaimed = artifact_service.sweep_unregistered_artifact_objects(
        db,
        spy,
        now=datetime.now(UTC) + timedelta(days=2),
        commit_batches=True,
    )
    assert reclaimed == 1
    assert object_last_modified(object_storage, orphan_key) is None

    # No ArtifactBlob lock may precede WorkspaceArtifactQuota within any transaction!
    tx_locks: list[str] = []
    for entry in tracer.events:
        if entry in {"COMMIT", "ROLLBACK"}:
            tx_locks.clear()
            continue
        if entry.startswith("LOCK "):
            table = entry.removeprefix("LOCK ")
            if table == "workspace_artifact_quotas":
                assert "artifact_blobs" not in tx_locks, (
                    f"Opposite lock order detected: {tracer.events}"
                )
            tx_locks.append(table)

    # Prefix list_objects scans run without holding any FOR UPDATE locks or open transaction.
    prefix_list_ios = [
        (arg, locks, in_tx)
        for name, arg, locks, in_tx in tracer.locks_during_io
        if name == "list_objects" and isinstance(arg, str) and arg.endswith("/")
    ]
    assert prefix_list_ios
    for arg, locks, in_tx in prefix_list_ios:
        assert not locks, f"Locks held during list_objects({arg!r}): {locks}"
        assert in_tx is False, f"DB transaction left open during list_objects({arg!r})"


def test_base_model_import_upload_and_legacy_migration_release_member_locks_during_io(
    db, object_storage
):
    user, workspace, project = _workspace_project(db, suffix="router-no-io-locks")
    workspace_service.add_member(db, workspace.id, user.id, role="admin")
    capability_service.set_capability(
        db, workspace.id, preset="full", overrides=[], actor_user_id=user.id
    )
    db.commit()

    # 1. Base-model import
    source = artifact_service.publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Importable source"),
        files=[
            *_neural_files(),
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
        ],
        actor_user_id=user.id,
    )
    db.commit()

    tracer = _LockAndIoTracer(db)
    spy = _StorageSpy(object_storage, tracer)
    import_payload = artifact_schemas.BaseModelImportCreate(
        source_package_id=source.id,
        provider="internal",
        source_model_id="org/import-test",
        exact_revision="rev-import-1",
        display_name="Imported model",
        license_name="apache-2.0",
        license_url="https://example.org/license",
        license_terms_sha256="b" * 64,
        access_mode="downloadable",
        model_family="deep_learning",
        model_type="transformer",
    )
    imported = artifact_router.import_base_model(
        project_id=project.id,
        data=import_payload,
        current_user=user,
        db=db,
        storage=spy,
    )
    assert imported.exact_revision == "rev-import-1"
    for io_name, _arg, locks, _in_tx in tracer.locks_during_io:
        if io_name in {"iter_bytes", "put_stream"}:
            assert not (locks & {"users", "workspace_members"}), (
                f"Member/user lock held during import {io_name}: {locks} ({tracer.events})"
            )
    assert "LOCK users" in tracer.events
    assert "LOCK workspace_members" in tracer.events

    # 2. Base-model upload (also check concurrent demotion during Phase 2 fails closed)
    tracer.events.clear()
    tracer.locks_during_io.clear()
    upload_meta = _upload_data(revision="rev-upload-1").model_dump_json()
    upload_files = [
        StarletteUploadFile(filename=f"f{i}", file=src)
        for i, src in enumerate(_upload_sources())
    ]
    uploaded = artifact_router.upload_base_model(
        project_id=project.id,
        upload_form=(upload_meta, upload_files),
        current_user=user,
        db=db,
        storage=spy,
    )
    assert uploaded.exact_revision == "rev-upload-1"
    for io_name, _arg, locks, _in_tx in tracer.locks_during_io:
        if io_name in {"iter_bytes", "put_stream"}:
            assert not (locks & {"users", "workspace_members"}), (
                f"Member/user lock held during upload {io_name}: {locks} ({tracer.events})"
            )
    assert "LOCK users" in tracer.events
    assert "LOCK workspace_members" in tracer.events

    # 3. Legacy checkpoint migration
    tracer.events.clear()
    tracer.locks_during_io.clear()
    legacy_payload = b"legacy-checkpoint-zip-bytes"
    legacy_stored = object_storage.put_stream(
        f"projects/{project.id}/legacy/cp-lock-test.zip",
        io.BytesIO(legacy_payload),
        length=len(legacy_payload),
        content_type="application/zip",
    )
    lineage = register_stored_artifact(
        db,
        project_id=project.id,
        artifact_type="model_checkpoint",
        stored=legacy_stored,
        manifest={"legacy": True},
        created_by_user_id=user.id,
    )
    checkpoint = ModelCheckpoint(
        project_id=project.id,
        artifact_id=lineage.id,
        model_type="sklearn_tfidf",
        training_mode="supervised",
        max_context_tokens=512,
        readiness="legacy_unverified",
    )
    db.add(checkpoint)
    db.commit()

    migrated = artifact_router.migrate_legacy_checkpoint_packages(
        project_id=project.id,
        checkpoint_id=checkpoint.id,
        limit=10,
        current_user=user,
        db=db,
        storage=spy,
    )
    assert migrated.migrated_count == 1
    for io_name, _arg, locks, _in_tx in tracer.locks_during_io:
        if io_name in {"iter_bytes", "put_stream"}:
            assert not (locks & {"users", "workspace_members"}), (
                f"Member/user lock held during migrate {io_name}: {locks} ({tracer.events})"
            )
    assert "LOCK users" in tracer.events
    assert "LOCK workspace_members" in tracer.events


def test_upload_base_model_rechecks_role_in_phase3_after_concurrent_demotion(
    db, object_storage, testing_session_factory
):
    user, workspace, project = _workspace_project(db, suffix="demote-phase2")
    workspace.kind = "team"
    workspace.capability_preset = "full"
    db.flush()
    workspace_service.add_member(db, workspace.id, user.id, role="manager")
    db.commit()

    demoted = False

    class _DemoteDuringUploadStorage:
        def __getattr__(self, name: str):
            return getattr(object_storage, name)

        def put_stream(self, *args, **kwargs):
            nonlocal demoted
            result = object_storage.put_stream(*args, **kwargs)
            if not demoted:
                demoted = True
                with testing_session_factory() as other_db:
                    member = (
                        other_db.query(WorkspaceMember)
                        .filter_by(workspace_id=workspace.id, user_id=user.id)
                        .one()
                    )
                    member.role = "annotator"
                    other_db.commit()
            return result

    upload_meta = _upload_data(revision="rev-demoted-1").model_dump_json()
    upload_files = [
        StarletteUploadFile(filename=f"f{i}", file=src)
        for i, src in enumerate(_upload_sources())
    ]
    with pytest.raises(ForbiddenError):
        artifact_router.upload_base_model(
            project_id=project.id,
            upload_form=(upload_meta, upload_files),
            current_user=user,
            db=db,
            storage=_DemoteDuringUploadStorage(),
        )
    assert demoted is True
    assert db.query(ArtifactPackage).filter_by(project_id=project.id).count() == 0
    assert (
        artifact_quota.workspace_artifact_quota_snapshot(
            db, workspace_id=workspace.id
        ).reserved_bytes
        == 0
    )
