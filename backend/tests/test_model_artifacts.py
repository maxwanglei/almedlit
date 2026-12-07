import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from al_medlit.auth.models import User
from al_medlit.auth.security import create_access_token
from al_medlit.core.exceptions import ConflictError, ValidationError
from al_medlit.core.storage import ObjectNotFoundError
from al_medlit.lineage.models import LineageEdge

# Import before the shared create_all fixture builds metadata. Production registration
# and Alembic integration are intentionally left to the parent implementation task.
from al_medlit.model_artifacts.models import (
    ArtifactBlob,
    ArtifactPackage,
    ArtifactPackageFile,
)
from al_medlit.model_artifacts.schemas import (
    ArtifactPackageCreate,
    ArtifactPackageReferenceCreate,
)
from al_medlit.model_artifacts.service import (
    PackageFileUpload,
    approve_artifact_package_purge,
    artifact_storage_usage,
    garbage_collect_artifact_blobs,
    iter_package_file,
    public_package_descriptor,
    publish_artifact_package,
    request_artifact_package_archive,
    update_artifact_package_retention,
    verify_artifact_package,
)
from al_medlit.project.models import Project
from al_medlit.workspace.models import Workspace, WorkspaceMember


def _workspace_project(db, *, suffix: str = "one", workspace=None):
    user = User(
        username=f"artifact-user-{suffix}",
        password_hash="not-used",
        display_name="Artifact User",
    )
    db.add(user)
    db.flush()
    if workspace is None:
        workspace = Workspace(
            name=f"Artifact workspace {suffix}",
            kind="individual",
            created_by=user.id,
        )
        db.add(workspace)
        db.flush()
    project = Project(
        name=f"Artifact project {suffix}",
        workspace_id=workspace.id,
        annotation_schema={},
        settings={},
    )
    db.add(project)
    db.commit()
    return user, workspace, project


def _neural_spec(**overrides):
    values = {
        "package_kind": "trained_model",
        "package_format": "safetensors",
        "display_name": "Evidence transformer",
        "model_family": "deep_learning",
        "model_type": "evidence_transformer",
        "readiness": "ready",
        "deployable": True,
        "task_contract": {
            "task": "evidence_block",
            "prediction_schema": "evidence-block-v1",
        },
        "runtime": {"transformers": "4.42.0"},
    }
    values.update(overrides)
    return ArtifactPackageCreate(**values)


def _neural_files():
    return [
        PackageFileUpload(
            "config.json",
            json.dumps({"architectures": ["EvidenceModel"]}).encode(),
            role="model_config",
            content_type="application/json",
        ),
        PackageFileUpload(
            "model.safetensors",
            b"small-safe-tensor-fixture",
            role="model_weights",
        ),
    ]


def test_publish_package_is_immutable_sanitized_and_verifiable(db, object_storage):
    user, _workspace, project = _workspace_project(db)
    spec = _neural_spec()
    files = _neural_files()
    package = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=spec,
        files=files,
        actor_user_id=user.id,
    )
    db.commit()

    blob_count = db.query(ArtifactBlob).count()
    repeated = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=spec,
        files=files,
        actor_user_id=user.id,
    )
    assert repeated.id == package.id
    assert db.query(ArtifactBlob).count() == blob_count

    assert package.file_count == 2
    assert package.logical_size_bytes == sum(item.size_bytes for item in package.files)
    assert package.lineage_artifact.content_hash == package.manifest_digest
    assert package.retention.retention_class == "indefinite"
    verify_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        package_id=package.id,
    )

    descriptor = public_package_descriptor(package)
    serialized = descriptor.model_dump_json()
    assert "storage_key" not in serialized
    assert "artifact-blobs" not in serialized
    assert descriptor.files[1].relative_path == "model.safetensors"

    package_file, chunks = iter_package_file(
        db,
        object_storage,
        project_id=project.id,
        package_id=package.id,
        relative_path="model.safetensors",
    )
    assert package_file.checksum_sha256 == hashlib.sha256(
        b"small-safe-tensor-fixture"
    ).hexdigest()
    assert b"".join(chunks) == b"small-safe-tensor-fixture"


def test_blobs_deduplicate_across_projects_only_inside_workspace(db, object_storage):
    user, workspace, first_project = _workspace_project(db, suffix="first")
    second_user, _workspace, second_project = _workspace_project(
        db,
        suffix="second",
        workspace=workspace,
    )
    first = publish_artifact_package(
        db,
        object_storage,
        project_id=first_project.id,
        data=_neural_spec(),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    second = publish_artifact_package(
        db,
        object_storage,
        project_id=second_project.id,
        data=_neural_spec(),
        files=_neural_files(),
        actor_user_id=second_user.id,
    )
    db.commit()

    first_weights = next(item for item in first.files if item.role == "model_weights")
    second_weights = next(item for item in second.files if item.role == "model_weights")
    assert first_weights.blob_id == second_weights.blob_id
    assert first.manifest_digest != second.manifest_digest

    usage = artifact_storage_usage(
        db,
        project_id=first_project.id,
        include_workspace_physical=True,
    )
    assert usage.package_count == 1
    assert usage.workspace_deduplicated_bytes == sum(item.size_bytes for item in first.files)
    assert usage.workspace_reclaimable_bytes == 0

    archive_time = datetime.now(UTC) - timedelta(days=8)
    request_artifact_package_archive(
        db,
        package=first,
        actor_user_id=user.id,
        reason="Retire first project copy",
        now=archive_time,
    )
    approve_artifact_package_purge(
        db,
        package=first,
        actor_user_id=user.id,
        reason="Approved first project purge",
    )
    db.commit()
    gc_result = garbage_collect_artifact_blobs(
        db,
        object_storage,
        workspace_id=workspace.id,
    )
    db.commit()
    assert gc_result.deleted_blob_count == 1  # only the first package manifest
    db.refresh(first_weights)
    assert first_weights.blob.status == "ready"
    assert object_storage.get_bytes(first_weights.blob.storage_key) == (
        b"small-safe-tensor-fixture"
    )
    assert second.retention.purged_at is None

    # Identical bytes in a different workspace receive a different physical record/key.
    third_user, _third_workspace, third_project = _workspace_project(db, suffix="third")
    third = publish_artifact_package(
        db,
        object_storage,
        project_id=third_project.id,
        data=_neural_spec(),
        files=_neural_files(),
        actor_user_id=third_user.id,
    )
    db.commit()
    third_weights = next(item for item in third.files if item.role == "model_weights")
    assert third_weights.blob_id != first_weights.blob_id


@pytest.mark.parametrize(
    ("upload", "message"),
    [
        (PackageFileUpload("../escape.safetensors", b"x"), "path"),
        (PackageFileUpload("model.pkl", b"x"), "unsafe"),
        (
            PackageFileUpload("model.safetensors", b"x", expected_checksum_sha256="0" * 64),
            "Checksum mismatch",
        ),
    ],
)
def test_manifest_path_format_and_hash_validation(db, object_storage, upload, message):
    suffix = hashlib.md5(message.encode()).hexdigest()
    user, _workspace, project = _workspace_project(db, suffix=suffix)
    with pytest.raises((ValidationError, ConflictError), match=message):
        publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(),
            files=[upload],
            actor_user_id=user.id,
        )
    assert db.query(ArtifactPackage).count() == 0


@pytest.mark.parametrize(
    ("relative_path", "message"),
    [
        (".pkl", "unsafe"),
        ("nested/.pt", "unsafe"),
        (".py", "unsafe"),
        (".sh", "unsafe"),
        ("nested/.SH", "unsafe"),
        (".joblib", "Joblib"),
        (".zip", "ZIP"),
    ],
)
def test_package_policy_rejects_unsafe_dotfiles(db, object_storage, relative_path, message):
    suffix = hashlib.md5(relative_path.encode()).hexdigest()
    user, _workspace, project = _workspace_project(db, suffix=suffix)
    with pytest.raises(ValidationError, match=message):
        publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(),
            files=[*_neural_files(), PackageFileUpload(relative_path, b"x")],
            actor_user_id=user.id,
        )
    assert db.query(ArtifactPackage).count() == 0


def test_peft_adapter_requires_and_records_immutable_base_reference(db, object_storage):
    user, _workspace, project = _workspace_project(db, suffix="peft")
    base = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(package_kind="base_model", model_family="llm_finetune"),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    adapter = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=ArtifactPackageCreate(
            package_kind="peft_adapter",
            package_format="peft-adapter",
            model_family="llm_finetune",
            model_type="lora",
            deployable=True,
            task_contract={"task": "evidence_block"},
            references=[
                ArtifactPackageReferenceCreate(
                    target_package_id=base.id,
                    relationship_type="uses_base_model",
                )
            ],
            retention_class="candidate",
        ),
        files=[
            PackageFileUpload(
                "adapter_config.json",
                b'{"peft_type":"LORA"}',
                role="adapter_config",
                content_type="application/json",
            ),
            PackageFileUpload(
                "adapter_model.safetensors",
                b"adapter",
                role="adapter_weights",
            ),
        ],
        actor_user_id=user.id,
    )
    db.commit()

    descriptor = public_package_descriptor(adapter)
    assert descriptor.references[0].target_manifest_digest == base.manifest_digest
    assert descriptor.retention.pinned is True
    edge = (
        db.query(LineageEdge)
        .filter(
            LineageEdge.upstream_artifact_id == base.lineage_artifact_id,
            LineageEdge.downstream_artifact_id == adapter.lineage_artifact_id,
            LineageEdge.relationship_type == "uses_base_model",
        )
        .one()
    )
    assert edge.metadata_ == {}


def test_failed_publication_rolls_back_database_references(db, object_storage, monkeypatch):
    user, _workspace, project = _workspace_project(db, suffix="failure")
    original = object_storage.put_stream
    calls = 0

    def fail_second_upload(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated object store outage")
        return original(*args, **kwargs)

    monkeypatch.setattr(object_storage, "put_stream", fail_second_upload)
    with pytest.raises(RuntimeError, match="outage"):
        publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(),
            files=_neural_files(),
            actor_user_id=user.id,
        )
    assert db.query(ArtifactPackage).count() == 0
    assert db.query(ArtifactBlob).count() == 0


def test_archive_purge_gc_preserves_tombstone_and_rehydrates_by_hash(
    db,
    object_storage,
):
    user, workspace, project = _workspace_project(db, suffix="purge")
    package = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    db.commit()
    blob_ids = {package.manifest_blob_id, *(item.blob_id for item in package.files)}
    blob_keys = {
        blob.storage_key
        for blob in db.query(ArtifactBlob).filter(ArtifactBlob.id.in_(blob_ids)).all()
    }
    archive_time = datetime.now(UTC) - timedelta(days=8)
    retention = request_artifact_package_archive(
        db,
        package=package,
        actor_user_id=user.id,
        reason="No longer an approved candidate",
        now=archive_time,
    )
    assert retention.purge_after == archive_time + timedelta(days=7)
    approve_artifact_package_purge(
        db,
        package=package,
        actor_user_id=user.id,
        reason="Manager approved storage purge",
    )
    db.commit()

    gc_result = garbage_collect_artifact_blobs(
        db,
        object_storage,
        workspace_id=workspace.id,
    )
    db.commit()
    assert gc_result.deleted_blob_count == len(blob_ids)
    assert {
        blob.status
        for blob in db.query(ArtifactBlob).filter(ArtifactBlob.id.in_(blob_ids)).all()
    } == {"purged"}
    for storage_key in blob_keys:
        with pytest.raises(ObjectNotFoundError):
            object_storage.get_bytes(storage_key)

    # Immutable package, file, and lineage rows remain as the audit tombstone.
    assert db.get(ArtifactPackage, package.id) is not None
    assert (
        db.query(ArtifactPackageFile)
        .filter(ArtifactPackageFile.package_id == package.id)
        .count()
        == 2
    )
    assert package.lineage_artifact is not None
    descriptor = public_package_descriptor(package)
    assert descriptor.retention.purged_at is not None
    assert descriptor.retention.purge_reason == "Manager approved storage purge"
    usage = artifact_storage_usage(
        db,
        project_id=project.id,
        include_workspace_physical=True,
    )
    assert usage.package_count == 0
    assert usage.logical_bytes == 0
    assert usage.workspace_physical_bytes == 0
    with pytest.raises(ConflictError, match="purged"):
        iter_package_file(
            db,
            object_storage,
            project_id=project.id,
            package_id=package.id,
            relative_path="model.safetensors",
        )
    with pytest.raises(ConflictError, match="cannot be republished"):
        publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(),
            files=_neural_files(),
            actor_user_id=user.id,
        )

    # A different project in the same trusted workspace may reuse the checksum;
    # publication rehydrates the tombstoned physical objects without reviving the
    # purged project's package.
    second_user, _workspace, second_project = _workspace_project(
        db,
        suffix="purge-rehydrate",
        workspace=workspace,
    )
    replacement = publish_artifact_package(
        db,
        object_storage,
        project_id=second_project.id,
        data=_neural_spec(),
        files=_neural_files(),
        actor_user_id=second_user.id,
    )
    db.commit()
    assert replacement.id != package.id
    assert {item.blob.status for item in replacement.files} == {"ready"}
    assert package.retention.purged_at is not None


def test_purge_requires_grace_and_archive_refuses_live_protections(db, object_storage):
    user, workspace, project = _workspace_project(db, suffix="retention-blockers")
    package = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    db.commit()
    request_artifact_package_archive(
        db,
        package=package,
        actor_user_id=user.id,
    )
    with pytest.raises(ConflictError, match="grace period"):
        approve_artifact_package_purge(
            db,
            package=package,
            actor_user_id=user.id,
            reason="Too early purge attempt",
        )
    db.rollback()

    pinned = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Pinned", pinned=True),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    db.commit()
    with pytest.raises(ConflictError, match="package pin"):
        request_artifact_package_archive(
            db,
            package=pinned,
            actor_user_id=user.id,
        )
    db.rollback()

    held = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Legally held"),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    update_artifact_package_retention(
        db,
        package=held,
        actor_user_id=user.id,
        legal_hold=True,
    )
    db.commit()
    with pytest.raises(ConflictError, match="legal hold"):
        request_artifact_package_archive(
            db,
            package=held,
            actor_user_id=user.id,
        )
    db.rollback()

    base = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(display_name="Referenced base"),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    _second_user, _workspace, second_project = _workspace_project(
        db,
        suffix="retention-dependent",
        workspace=workspace,
    )
    publish_artifact_package(
        db,
        object_storage,
        project_id=second_project.id,
        data=_neural_spec(
            display_name="Dependent package",
            references=[
                ArtifactPackageReferenceCreate(
                    target_package_id=base.id,
                    relationship_type="uses_base_model",
                )
            ],
        ),
        files=_neural_files(),
        actor_user_id=user.id,
    )
    db.commit()
    with pytest.raises(ConflictError, match="package dependency"):
        request_artifact_package_archive(
            db,
            package=base,
            actor_user_id=user.id,
        )


def test_prepare_files_closes_handles_sequentially_and_bounds_memory(monkeypatch):
    import io
    import tempfile
    import tracemalloc
    from pathlib import Path

    from al_medlit.model_artifacts.service import _prepare_files

    opened_stage_handles: list[object] = []
    original_path_open = Path.open

    def tracking_path_open(self, mode="r", *args, **kwargs):
        handle = original_path_open(self, mode, *args, **kwargs)
        if str(self).startswith(tempfile.gettempdir()):
            opened_stage_handles.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", tracking_path_open)

    class _StreamingZeroSource(io.RawIOBase):
        def __init__(self, total_bytes: int, on_first_read=None) -> None:
            self._remaining = total_bytes
            self._on_first_read = on_first_read
            self._started = False

        def readable(self) -> bool:
            return True

        def read(self, size: int = -1) -> bytes:
            if not self._started:
                self._started = True
                if self._on_first_read is not None:
                    self._on_first_read()
            if self._remaining <= 0:
                return b""
            n = self._remaining if size is None or size < 0 else min(size, self._remaining)
            self._remaining -= n
            return b"\x00" * n

    prior_handles_closed_during_next: list[bool] = []

    def assert_previous_closed() -> None:
        prior_handles_closed_during_next.append(
            len(opened_stage_handles) >= 2
            and all(h.closed for h in opened_stage_handles[:-1])
            and not opened_stage_handles[-1].closed
        )

    file_bytes = 3 * 1024 * 1024
    uploads = [
        PackageFileUpload(
            "config.json",
            b'{"model_type":"tiny"}',
            role="model_config",
            content_type="application/json",
        ),
        PackageFileUpload(
            "shard-01.safetensors",
            _StreamingZeroSource(file_bytes, on_first_read=assert_previous_closed),
            role="model_weights",
        ),
        PackageFileUpload(
            "shard-02.safetensors",
            _StreamingZeroSource(file_bytes, on_first_read=assert_previous_closed),
            role="model_weights",
        ),
        PackageFileUpload(
            "shard-03.safetensors",
            _StreamingZeroSource(file_bytes, on_first_read=assert_previous_closed),
            role="model_weights",
        ),
    ]

    tracemalloc.start()
    try:
        prepared = _prepare_files(uploads)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    try:
        # 4 write handles (one per file) + 1 read handle for config.json inspection.
        assert len(opened_stage_handles) == len(uploads) + 1
        assert prior_handles_closed_during_next == [True, True, True]
        assert all(handle.closed for handle in opened_stage_handles)
        assert peak_bytes <= 1024 * 1024, f"Peak memory exceeded 1 MiB: {peak_bytes}"
        staging_dirs = {item.staged_path.parent for item in prepared}
        assert len(staging_dirs) == 1
        staging_dir = next(iter(staging_dirs))
        assert all(item.staged_path.is_file() for item in prepared)
    finally:
        for item in prepared:
            item.close()

    assert not staging_dir.exists()


def test_failed_phase2_and_phase3_publication_clean_staging_release_quota_and_queue_orphans(
    db,
    object_storage,
    monkeypatch,
):
    import tempfile
    from pathlib import Path

    from al_medlit.model_artifacts import quota as artifact_quota
    from al_medlit.model_artifacts import service as artifact_service
    from al_medlit.storage_reclaim.models import OrphanedStorageObject
    from al_medlit.storage_reclaim.service import reclaim_orphaned_objects

    user, workspace, project = _workspace_project(db, suffix="phase-failure")
    stage_dirs: list[Path] = []
    original_temp_dir = tempfile.TemporaryDirectory

    class _TrackingTempDir(original_temp_dir):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if str(kwargs.get("prefix", "")).startswith("al-medlit-artifact-stage-"):
                stage_dirs.append(Path(self.name))

    monkeypatch.setattr(artifact_service.tempfile, "TemporaryDirectory", _TrackingTempDir)

    original_put_stream = object_storage.put_stream
    put_calls = 0

    def fail_on_second_upload(*args, **kwargs):
        nonlocal put_calls
        put_calls += 1
        if put_calls == 2:
            raise RuntimeError("simulated Phase 2 S3 failure")
        return original_put_stream(*args, **kwargs)

    monkeypatch.setattr(object_storage, "put_stream", fail_on_second_upload)

    with pytest.raises(RuntimeError, match="simulated Phase 2 S3 failure"):
        publish_artifact_package(
            db,
            object_storage,
            project_id=project.id,
            data=_neural_spec(display_name="Phase 2 failure"),
            files=_neural_files(),
            actor_user_id=user.id,
        )

    assert len(stage_dirs) == 1
    assert not stage_dirs[0].exists()
    assert db.query(ArtifactPackage).count() == 0
    assert db.query(ArtifactBlob).count() == 0
    snapshot = artifact_quota.workspace_artifact_quota_snapshot(db, workspace_id=workspace.id)
    assert snapshot.reserved_bytes == 0
    assert snapshot.used_bytes == 0
    orphans = db.query(OrphanedStorageObject).all()
    assert len(orphans) == 1
    orphan_key = orphans[0].storage_key
    assert object_storage.get_bytes(orphan_key)

    reclaimed = reclaim_orphaned_objects(
        db,
        object_storage,
        now=datetime.now(UTC) + timedelta(hours=1),
    )
    db.commit()
    assert reclaimed.reclaimed_count == 1
    with pytest.raises(ObjectNotFoundError):
        object_storage.get_bytes(orphan_key)

    # Phase 3 failure after all Phase 2 uploads succeeded (files + manifest).
    monkeypatch.setattr(object_storage, "put_stream", original_put_stream)
    original_admit = artifact_quota.admit_artifact_publication

    def fail_phase3_admit(*args, **kwargs):
        raise ConflictError("simulated Phase 3 DB conflict")

    monkeypatch.setattr(artifact_quota, "admit_artifact_publication", fail_phase3_admit)
    try:
        with pytest.raises(ConflictError, match="simulated Phase 3 DB conflict"):
            publish_artifact_package(
                db,
                object_storage,
                project_id=project.id,
                data=_neural_spec(display_name="Phase 3 failure"),
                files=_neural_files(),
                actor_user_id=user.id,
            )
    finally:
        monkeypatch.setattr(artifact_quota, "admit_artifact_publication", original_admit)

    assert len(stage_dirs) == 2
    assert not stage_dirs[1].exists()
    assert db.query(ArtifactPackage).count() == 0
    assert db.query(ArtifactBlob).count() == 0
    snapshot = artifact_quota.workspace_artifact_quota_snapshot(db, workspace_id=workspace.id)
    assert snapshot.reserved_bytes == 0
    assert snapshot.used_bytes == 0
    phase3_orphans = db.query(OrphanedStorageObject).all()
    assert len(phase3_orphans) == 3  # config.json, model.safetensors, and manifest
    reclaimed = reclaim_orphaned_objects(
        db,
        object_storage,
        now=datetime.now(UTC) + timedelta(hours=1),
    )
    db.commit()
    assert reclaimed.reclaimed_count == 3


def test_garbage_collect_task_pages_past_partial_skip_locked_batches(
    db,
    testing_session_factory,
    object_storage,
    monkeypatch,
):
    from al_medlit.model_artifacts import service as artifact_service
    from al_medlit.model_artifacts.service import (
        ArtifactGarbageCollectionResult,
        PurgedPackagePayloadCollectionResult,
    )
    from al_medlit.training import tasks as training_tasks

    monkeypatch.setattr(training_tasks, "SessionLocal", testing_session_factory)
    monkeypatch.setattr(training_tasks, "get_object_storage", lambda: object_storage)
    monkeypatch.setattr(
        artifact_service,
        "sweep_unregistered_artifact_objects",
        lambda *_args, **_kwargs: 0,
    )

    payload_batches = iter(
        [
            PurgedPackagePayloadCollectionResult(
                processed_package_count=2,
                last_scanned_retention_id=10,
            ),
            PurgedPackagePayloadCollectionResult(
                processed_package_count=1,
                last_scanned_retention_id=20,
            ),
            PurgedPackagePayloadCollectionResult(
                processed_package_count=0,
                last_scanned_retention_id=None,
            ),
        ]
    )
    payload_after_ids: list[int] = []

    def fake_payload_gc(_db, _storage, *, workspace_id=None, limit=1000, after_retention_id=0):
        payload_after_ids.append(after_retention_id)
        return next(payload_batches)

    blob_batches = iter(
        [
            ArtifactGarbageCollectionResult(
                scanned_blob_count=2,
                deleted_blob_count=2,
                reclaimed_bytes=200,
                last_scanned_blob_id=3,
            ),
            ArtifactGarbageCollectionResult(
                scanned_blob_count=1,
                deleted_blob_count=1,
                reclaimed_bytes=100,
                last_scanned_blob_id=6,
            ),
            ArtifactGarbageCollectionResult(
                scanned_blob_count=0,
                deleted_blob_count=0,
                reclaimed_bytes=0,
                last_scanned_blob_id=None,
            ),
        ]
    )
    blob_after_ids: list[int] = []

    def fake_blob_gc(_db, _storage, *, workspace_id=None, limit=1000, after_blob_id=0):
        blob_after_ids.append(after_blob_id)
        return next(blob_batches)

    monkeypatch.setattr(
        artifact_service,
        "garbage_collect_purged_package_payloads",
        fake_payload_gc,
    )
    monkeypatch.setattr(
        artifact_service,
        "garbage_collect_artifact_blobs",
        fake_blob_gc,
    )

    summary = training_tasks.garbage_collect_artifact_blobs_task(limit=3)

    assert payload_after_ids == [0, 10, 20]
    assert blob_after_ids == [0, 3, 6]
    assert summary == {
        "unregistered_object_count": 0,
        "processed_package_count": 3,
        "scanned_blob_count": 3,
        "deleted_blob_count": 3,
        "reclaimed_bytes": 300,
    }


def test_garbage_collect_task_real_db_continues_past_partial_batch_and_caps_iterations(
    db,
    testing_session_factory,
    object_storage,
    monkeypatch,
):
    from al_medlit.model_artifacts import quota as artifact_quota
    from al_medlit.model_artifacts import service as artifact_service
    from al_medlit.training import tasks as training_tasks

    user, workspace, _project = _workspace_project(db, suffix="gc-real-partial")
    blobs = []
    for idx in range(5):
        payload = f"orphan-blob-{idx}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        key = f"workspaces/{workspace.id}/artifact-blobs/sha256/{digest[:2]}/{digest}"
        object_storage.put_bytes(key, payload)
        blob = ArtifactBlob(
            workspace_id=workspace.id,
            checksum_sha256=digest,
            size_bytes=len(payload),
            content_type="application/octet-stream",
            storage_key=key,
            status="ready",
            created_by_user_id=user.id,
        )
        db.add(blob)
        blobs.append(blob)
    db.commit()

    monkeypatch.setattr(training_tasks, "SessionLocal", testing_session_factory)
    monkeypatch.setattr(training_tasks, "get_object_storage", lambda: object_storage)
    monkeypatch.setattr(
        artifact_service,
        "sweep_unregistered_artifact_objects",
        lambda *_args, **_kwargs: 0,
    )

    original_lock_quota = artifact_quota.lock_workspace_artifact_quota
    flipped = False

    def flip_second_blob_once(session, *, workspace_id):
        nonlocal flipped
        result = original_lock_quota(session, workspace_id=workspace_id)
        if not flipped:
            flipped = True
            # Simulate a concurrent GC/lock taking blob #2 after candidate_rows
            # discovery, making batch 1 return 2 (< limit=3) candidates.
            session.query(ArtifactBlob).filter(ArtifactBlob.id == blobs[1].id).update(
                {ArtifactBlob.status: "purged"}
            )
            session.flush()
        return result

    monkeypatch.setattr(artifact_quota, "lock_workspace_artifact_quota", flip_second_blob_once)

    summary = training_tasks.garbage_collect_artifact_blobs_task(limit=3)
    assert summary["scanned_blob_count"] == 4
    assert summary["deleted_blob_count"] == 4
    db.expire_all()
    remaining_ready = db.query(ArtifactBlob).filter(ArtifactBlob.status == "ready").all()
    assert remaining_ready == []

    # Verify iteration cap stops runaway cursors cleanly.
    calls = 0

    def infinite_blob_gc(_db, _storage, *, workspace_id=None, limit=1000, after_blob_id=0):
        nonlocal calls
        calls += 1
        return artifact_service.ArtifactGarbageCollectionResult(
            scanned_blob_count=1,
            deleted_blob_count=0,
            reclaimed_bytes=0,
            last_scanned_blob_id=after_blob_id + 1,
        )

    monkeypatch.setattr(training_tasks, "_MAX_GC_BATCHES", 5)
    monkeypatch.setattr(
        artifact_service,
        "garbage_collect_purged_package_payloads",
        lambda *_args, **_kwargs: artifact_service.PurgedPackagePayloadCollectionResult(0, None),
    )
    monkeypatch.setattr(artifact_service, "garbage_collect_artifact_blobs", infinite_blob_gc)
    capped = training_tasks.garbage_collect_artifact_blobs_task(limit=10)
    assert calls == 5
    assert capped["scanned_blob_count"] == 5


def test_garbage_collect_artifact_blobs_advances_cursor_past_empty_or_partial_skip_locked_batch(
    db,
    object_storage,
    monkeypatch,
):
    from al_medlit.model_artifacts import quota as artifact_quota

    user, workspace, _project = _workspace_project(db, suffix="gc-empty-skip-locked")
    blobs = []
    for idx in range(6):
        payload = f"skip-locked-cursor-blob-{idx}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        key = f"workspaces/{workspace.id}/artifact-blobs/sha256/{digest[:2]}/{digest}"
        object_storage.put_bytes(key, payload)
        blob = ArtifactBlob(
            workspace_id=workspace.id,
            checksum_sha256=digest,
            size_bytes=len(payload),
            content_type="application/octet-stream",
            storage_key=key,
            status="ready",
            created_by_user_id=user.id,
        )
        db.add(blob)
        blobs.append(blob)
    db.commit()

    original_lock_quota = artifact_quota.lock_workspace_artifact_quota
    step = 0

    def simulate_concurrent_skip_locked(session, *, workspace_id):
        nonlocal step
        result = original_lock_quota(session, workspace_id=workspace_id)
        step += 1
        if step == 1:
            # All 3 candidate_ids in global batch 1 become unavailable before skip-locked.
            session.query(ArtifactBlob).filter(
                ArtifactBlob.id.in_([blobs[0].id, blobs[1].id, blobs[2].id])
            ).update({ArtifactBlob.status: "purged"}, synchronize_session=False)
            session.flush()
        elif step == 2:
            # Trailing row in global batch 2 is skipped while earlier rows are scanned.
            session.query(ArtifactBlob).filter(ArtifactBlob.id == blobs[5].id).update(
                {ArtifactBlob.status: "purged"}, synchronize_session=False
            )
            session.flush()
        return result

    monkeypatch.setattr(
        artifact_quota, "lock_workspace_artifact_quota", simulate_concurrent_skip_locked
    )

    batch1 = garbage_collect_artifact_blobs(db, object_storage, limit=3, after_blob_id=0)
    db.commit()
    assert batch1.scanned_blob_count == 0
    assert batch1.deleted_blob_count == 0
    assert batch1.last_scanned_blob_id == blobs[2].id

    batch2 = garbage_collect_artifact_blobs(
        db, object_storage, limit=3, after_blob_id=batch1.last_scanned_blob_id
    )
    db.commit()
    assert batch2.scanned_blob_count == 2
    assert batch2.deleted_blob_count == 2
    assert batch2.last_scanned_blob_id == blobs[5].id

    # Empty global scan (no candidate_ids) and empty workspace scan both return None.
    empty_global = garbage_collect_artifact_blobs(
        db, object_storage, limit=3, after_blob_id=batch2.last_scanned_blob_id
    )
    assert empty_global.last_scanned_blob_id is None
    empty_workspace = garbage_collect_artifact_blobs(
        db, object_storage, workspace_id=workspace.id, limit=3, after_blob_id=0
    )
    assert empty_workspace.last_scanned_blob_id is None


def test_garbage_collect_task_advances_past_empty_skip_locked_first_batch(
    db,
    testing_session_factory,
    object_storage,
    monkeypatch,
):
    from al_medlit.model_artifacts import quota as artifact_quota
    from al_medlit.model_artifacts import service as artifact_service
    from al_medlit.training import tasks as training_tasks

    user, workspace, _project = _workspace_project(db, suffix="gc-task-empty-first")
    blobs = []
    for idx in range(5):
        payload = f"orphan-empty-batch-blob-{idx}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        key = f"workspaces/{workspace.id}/artifact-blobs/sha256/{digest[:2]}/{digest}"
        object_storage.put_bytes(key, payload)
        blob = ArtifactBlob(
            workspace_id=workspace.id,
            checksum_sha256=digest,
            size_bytes=len(payload),
            content_type="application/octet-stream",
            storage_key=key,
            status="ready",
            created_by_user_id=user.id,
        )
        db.add(blob)
        blobs.append(blob)
    db.commit()
    blob_ids = [blob.id for blob in blobs]
    blob_keys = [blob.storage_key for blob in blobs]

    monkeypatch.setattr(training_tasks, "SessionLocal", testing_session_factory)
    monkeypatch.setattr(training_tasks, "get_object_storage", lambda: object_storage)
    monkeypatch.setattr(
        artifact_service,
        "sweep_unregistered_artifact_objects",
        lambda *_args, **_kwargs: 0,
    )

    original_lock_quota = artifact_quota.lock_workspace_artifact_quota
    flipped = False

    def flip_entire_first_batch_once(session, *, workspace_id):
        nonlocal flipped
        result = original_lock_quota(session, workspace_id=workspace_id)
        if not flipped:
            flipped = True
            session.query(ArtifactBlob).filter(
                ArtifactBlob.id.in_(blob_ids[:3])
            ).update({ArtifactBlob.status: "purged"}, synchronize_session=False)
            session.flush()
        return result

    monkeypatch.setattr(
        artifact_quota, "lock_workspace_artifact_quota", flip_entire_first_batch_once
    )

    summary = training_tasks.garbage_collect_artifact_blobs_task(limit=3)
    assert summary["scanned_blob_count"] == 2
    assert summary["deleted_blob_count"] == 2
    db.expire_all()
    remaining_ids = {
        blob.id for blob in db.query(ArtifactBlob).filter(ArtifactBlob.status == "ready").all()
    }
    assert remaining_ids == set()
    for later_key in blob_keys[3:]:
        with pytest.raises(ObjectNotFoundError):
            object_storage.get_bytes(later_key)


class _StorageAdapter:
    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def test_three_phase_publish_commits_temp_reservation_before_phase2_storage_io(
    db, object_storage
):
    user, workspace, project = _workspace_project(db, suffix="phase2-no-tx")
    observed_in_tx: list[tuple[str, bool]] = []

    class _TxCheckingStorage(_StorageAdapter):
        def put_stream(
            self,
            key: str,
            stream,
            *,
            length: int | None = None,
            content_type: str = "application/octet-stream",
            chunk_size: int = 1024 * 1024,
        ):
            observed_in_tx.append((key, db.in_transaction()))
            return self._inner.put_stream(
                key,
                stream,
                length=length,
                content_type=content_type,
                chunk_size=chunk_size,
            )

    payload = b"three-phase-payload-no-open-tx"
    package = publish_artifact_package(
        db,
        _TxCheckingStorage(object_storage),
        project_id=project.id,
        data=ArtifactPackageCreate(
            package_kind="trained_model",
            package_format="skops",
            display_name="Phase2 clean session",
            readiness="ready",
            deployable=True,
            loader_policy="safe",
            task_contract={"task": "classification"},
        ),
        files=[
            PackageFileUpload(
                relative_path="model.skops",
                source=payload,
                role="model_weights",
                content_type="application/octet-stream",
            )
        ],
        actor_user_id=user.id,
    )
    assert package.id is not None
    assert len(observed_in_tx) >= 2
    assert all(in_tx is False for _key, in_tx in observed_in_tx), observed_in_tx


def test_failed_three_phase_rehydration_of_purged_blob_is_queued_and_reclaimed(
    db, object_storage
):
    from al_medlit.storage_reclaim.models import OrphanedStorageObject
    from al_medlit.storage_reclaim.service import reclaim_orphaned_objects

    user, workspace, project = _workspace_project(db, suffix="rehydrate-purged")
    reused_payload = b"rehydrate-after-purge-bytes"

    first = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=ArtifactPackageCreate(
            package_kind="trained_model",
            package_format="skops",
            display_name="Original purged package",
            readiness="ready",
            deployable=True,
            loader_policy="safe",
            task_contract={"task": "classification"},
        ),
        files=[
            PackageFileUpload(
                relative_path="model.skops",
                source=reused_payload,
                role="model_weights",
                content_type="application/octet-stream",
            )
        ],
        actor_user_id=user.id,
    )
    blob_id = first.files[0].blob_id
    blob_key = first.files[0].blob.storage_key
    archive_time = datetime.now(UTC) - timedelta(days=8)
    request_artifact_package_archive(
        db,
        package=first,
        actor_user_id=user.id,
        reason="retire original",
        now=archive_time,
    )
    db.commit()
    approve_artifact_package_purge(
        db,
        package=first,
        actor_user_id=user.id,
        reason="purge original blob",
    )
    db.commit()
    garbage_collect_artifact_blobs(db, object_storage, workspace_id=workspace.id)
    db.commit()

    purged_blob = db.get(ArtifactBlob, blob_id)
    assert purged_blob is not None
    assert purged_blob.status == "purged"
    with pytest.raises(ObjectNotFoundError):
        object_storage.get_bytes(blob_key)

    class _FailManifestAfterRehydrateStorage(_StorageAdapter):
        def put_stream(
            self,
            key: str,
            stream,
            *,
            length: int | None = None,
            content_type: str = "application/octet-stream",
            chunk_size: int = 1024 * 1024,
        ):
            if "manifests/" in key or key != blob_key:
                raise RuntimeError("manifest upload failed")
            return self._inner.put_stream(
                key,
                stream,
                length=length,
                content_type=content_type,
                chunk_size=chunk_size,
            )

    with pytest.raises(RuntimeError, match="manifest upload failed"):
        publish_artifact_package(
            db,
            _FailManifestAfterRehydrateStorage(object_storage),
            project_id=project.id,
            data=ArtifactPackageCreate(
                package_kind="trained_model",
                package_format="skops",
                display_name="Republished package failing at manifest",
                readiness="ready",
                deployable=True,
                loader_policy="safe",
                task_contract={"task": "classification"},
            ),
            files=[
                PackageFileUpload(
                    relative_path="model.skops",
                    source=reused_payload,
                    role="model_weights",
                    content_type="application/octet-stream",
                )
            ],
            actor_user_id=user.id,
        )

    assert object_storage.get_bytes(blob_key) == reused_payload
    orphans = db.query(OrphanedStorageObject).all()
    assert [entry.storage_key for entry in orphans] == [blob_key]

    reclaimed = reclaim_orphaned_objects(
        db,
        object_storage,
        now=datetime.now(UTC) + timedelta(hours=1),
    )
    db.commit()
    assert reclaimed.reclaimed_count == 1
    assert db.query(OrphanedStorageObject).count() == 0
    with pytest.raises(ObjectNotFoundError):
        object_storage.get_bytes(blob_key)


def test_three_phase_reuse_blocks_concurrent_archive_during_phase2_verification(
    db, object_storage, testing_session_factory
):
    user, _workspace, project = _workspace_project(db, suffix="reuse-archive-race")
    package_data = ArtifactPackageCreate(
        package_kind="trained_model",
        package_format="skops",
        display_name="Reusable package",
        readiness="ready",
        deployable=True,
        loader_policy="safe",
        task_contract={"task": "classification"},
    )
    payload = b"immutable-reusable-weights"
    published = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=package_data,
        files=[
            PackageFileUpload(
                relative_path="model.skops",
                source=payload,
                role="model_weights",
                content_type="application/octet-stream",
            )
        ],
        actor_user_id=user.id,
    )

    archived_during_verify = False

    class _ArchiveDuringVerifyStorage(_StorageAdapter):
        def iter_bytes(self, key: str, *, chunk_size: int = 1024 * 1024):
            nonlocal archived_during_verify
            if not archived_during_verify:
                archived_during_verify = True
                with testing_session_factory() as other_db:
                    other_pkg = other_db.get(ArtifactPackage, published.id)
                    assert other_pkg is not None
                    request_artifact_package_archive(
                        other_db,
                        package=other_pkg,
                        actor_user_id=user.id,
                        reason="archived concurrently during Phase 2 verify",
                    )
                    other_db.commit()
            return self._inner.iter_bytes(key, chunk_size=chunk_size)

    with pytest.raises(ConflictError, match="archived or purged"):
        publish_artifact_package(
            db,
            _ArchiveDuringVerifyStorage(object_storage),
            project_id=project.id,
            data=package_data,
            files=[
                PackageFileUpload(
                    relative_path="model.skops",
                    source=payload,
                    role="model_weights",
                    content_type="application/octet-stream",
                )
            ],
            actor_user_id=user.id,
            verify_reused_blobs=True,
            reservation_id=None,
        )
    assert archived_during_verify is True


def test_list_artifact_packages_filters_trainer_visibility_before_limit(
    db, client, object_storage
):
    manager, workspace, project = _workspace_project(db, suffix="list-visibility")
    workspace.capability_preset = "full"
    trainer = User(
        username="artifact-visibility-trainer",
        password_hash="not-used",
        display_name="Trainer",
    )
    db.add(trainer)
    db.flush()
    db.add_all(
        [
            WorkspaceMember(workspace_id=workspace.id, user_id=manager.id, role="manager"),
            WorkspaceMember(workspace_id=workspace.id, user_id=trainer.id, role="trainer"),
        ]
    )
    db.commit()

    visible_first = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(
            display_name="Visible older",
            license_info={"access_mode": "downloadable"},
        ),
        files=_neural_files(),
        actor_user_id=manager.id,
    )
    visible_second = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(
            display_name="Visible newer",
            license_info={"access_mode": "execution_only"},
        ),
        files=_neural_files(),
        actor_user_id=manager.id,
    )
    hidden_manager_only = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(
            display_name="Hidden manager only",
            license_info={"access_mode": "manager_only"},
        ),
        files=_neural_files(),
        actor_user_id=manager.id,
    )
    hidden_archived = publish_artifact_package(
        db,
        object_storage,
        project_id=project.id,
        data=_neural_spec(
            display_name="Hidden archived",
            license_info={"access_mode": "downloadable"},
        ),
        files=_neural_files(),
        actor_user_id=manager.id,
    )
    request_artifact_package_archive(
        db,
        package=hidden_archived,
        actor_user_id=manager.id,
        reason="Retired before trainer list",
    )
    db.commit()

    trainer_headers = {"Authorization": f"Bearer {create_access_token(trainer.id)}"}
    manager_headers = {"Authorization": f"Bearer {create_access_token(manager.id)}"}

    trainer_two = client.get(
        f"/api/projects/{project.id}/artifact-packages",
        params={"limit": 2},
        headers=trainer_headers,
    )
    assert trainer_two.status_code == 200, trainer_two.text
    assert [pkg["id"] for pkg in trainer_two.json()] == [visible_second.id, visible_first.id]

    trainer_one = client.get(
        f"/api/projects/{project.id}/artifact-packages",
        params={"limit": 1},
        headers=trainer_headers,
    )
    assert trainer_one.status_code == 200, trainer_one.text
    assert [pkg["id"] for pkg in trainer_one.json()] == [visible_second.id]

    manager_two = client.get(
        f"/api/projects/{project.id}/artifact-packages",
        params={"limit": 2},
        headers=manager_headers,
    )
    assert manager_two.status_code == 200, manager_two.text
    assert [pkg["id"] for pkg in manager_two.json()] == [hidden_archived.id, hidden_manager_only.id]

