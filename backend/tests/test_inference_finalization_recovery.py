from datetime import UTC, datetime, timedelta

import pytest
from test_inference_candidate_queries import _inference_scope
from test_inference_execution import (
    DECODER_CONFIG,
    ONE_HOT,
    _candidates,
    _finalize,
    _runner_result,
    _sentence_scorer_checkpoint,
)

from al_medlit.core.exceptions import ConflictError
from al_medlit.inference import execution, service
from al_medlit.inference.models import InferenceWindow
from al_medlit.lineage.models import LineageArtifact
from al_medlit.storage_reclaim.models import OrphanedStorageObject
from al_medlit.storage_reclaim.service import reclaim_orphaned_objects
from al_medlit.training import remote_cleanup
from al_medlit.training.compute.base import ComputeBackendError, ComputeSubmission
from al_medlit.training.compute.slurm import SSHSlurmComputeBackend


def _scope_and_result(
    db, object_storage, tmp_path, *, labels=("B", "I", "O", "O"), run_status="running"
):
    threshold = 0.5
    scope = _inference_scope(
        db,
        checkpoint_manifest={"model_type": "evidence_svm"},
        checkpoint_object=_sentence_scorer_checkpoint(
            tmp_path, object_storage, model_type="evidence_svm", threshold=threshold
        ),
        decoder_config=DECODER_CONFIG,
        run_status=run_status,
        with_window=False,
    )
    scope.run.metrics = {"remote_result_ready": True}
    db.commit()
    result = _runner_result(
        scope,
        {"window-0": {ordinal: ONE_HOT[label] for ordinal, label in enumerate(labels)}},
    )
    result["sentence_score_threshold"] = threshold
    return scope, result


def _artifact_count(db, run, artifact_type):
    return (
        db.query(LineageArtifact)
        .filter(
            LineageArtifact.project_id == run.project_id,
            LineageArtifact.artifact_type == artifact_type,
        )
        .count()
    )


@pytest.mark.parametrize("failure_stage", ["candidates", "log"])
def test_remote_finalization_rolls_back_failed_outputs_and_retries(
    db, object_storage, tmp_path, monkeypatch, failure_stage
):
    scope, inference_result = _scope_and_result(db, object_storage, tmp_path)
    original_put_file = object_storage.put_file

    def fail_candidate_storage(*args, **kwargs):
        raise RuntimeError("candidate storage unavailable")

    def fail_log_upload(key, *args, **kwargs):
        if key.endswith("-infer.log"):
            raise RuntimeError("log upload unavailable")
        return original_put_file(key, *args, **kwargs)

    with monkeypatch.context() as failure:
        if failure_stage == "candidates":
            failure.setattr(service, "persist_decoder_result", fail_candidate_storage)
        else:
            failure.setattr(object_storage, "put_file", fail_log_upload)
        with pytest.raises(RuntimeError, match="unavailable"):
            _finalize(db, object_storage, tmp_path, scope, inference_result)

    assert scope.run.status == "running"
    assert scope.run.diagnostics_artifact_id is None
    assert _candidates(db, scope.run.id) == []
    assert db.query(InferenceWindow).filter(InferenceWindow.run_id == scope.run.id).count() == 0
    assert _artifact_count(db, scope.run, "inference_diagnostics") == 0
    assert _artifact_count(db, scope.run, "inference_log") == 0

    run = _finalize(db, object_storage, tmp_path, scope, inference_result)

    assert run.status == "succeeded"
    assert len(_candidates(db, run.id)) == 1
    assert run.metrics["candidate_count"] == 1
    assert run.metrics["inference_log_artifact_id"] is not None
    assert _artifact_count(db, run, "inference_diagnostics") == 1
    assert _artifact_count(db, run, "inference_log") == 1


def test_remote_finalization_recovers_preexisting_partial_diagnostics(
    db, object_storage, tmp_path
):
    scope, inference_result = _scope_and_result(
        db, object_storage, tmp_path, run_status="succeeded"
    )
    diagnostics_id = service.store_inference_diagnostics(
        db,
        object_storage,
        run_id=scope.run.id,
        diagnostics=inference_result,
        actor_user_id=scope.user.id,
    )

    run = _finalize(db, object_storage, tmp_path, scope, inference_result)

    assert run.diagnostics_artifact_id == diagnostics_id
    assert len(_candidates(db, run.id)) == 1
    assert run.metrics["candidate_count"] == 1
    assert run.metrics["inference_log_artifact_id"] is not None
    assert _artifact_count(db, run, "inference_diagnostics") == 1
    assert _artifact_count(db, run, "inference_log") == 1


def test_remote_finalization_with_no_candidates_is_complete_on_retry(
    db, object_storage, tmp_path, monkeypatch
):
    scope, inference_result = _scope_and_result(
        db, object_storage, tmp_path, labels=("O", "O", "O", "O")
    )
    run = _finalize(db, object_storage, tmp_path, scope, inference_result)
    artifact_ids = (run.diagnostics_artifact_id, run.metrics["inference_log_artifact_id"])

    def unavailable_storage(*args, **kwargs):
        raise RuntimeError("storage is offline after finalization")

    monkeypatch.setattr(object_storage, "put_file", unavailable_storage)
    monkeypatch.setattr(object_storage, "put_stream", unavailable_storage)
    run = _finalize(db, object_storage, tmp_path, scope, inference_result)

    assert run.status == "succeeded"
    assert _candidates(db, run.id) == []
    assert run.metrics["candidate_count"] == 0
    assert (run.diagnostics_artifact_id, run.metrics["inference_log_artifact_id"]) == artifact_ids
    assert _artifact_count(db, run, "inference_diagnostics") == 1
    assert _artifact_count(db, run, "inference_log") == 1


def test_consecutive_inference_bundle_uploads_use_distinct_keys_and_do_not_collide_with_orphans(
    db, object_storage, tmp_path
):
    scope, _ = _scope_and_result(db, object_storage, tmp_path, run_status="queued")
    scope.run.compute_profile.backend = "ssh_slurm"
    scope.run.window_config = {"max_tokens": 4096, "overlap_tokens": 512, "aggregation": "mean"}
    scope.run.metrics = {}
    db.commit()

    attempts = 0
    backend = object.__new__(SSHSlurmComputeBackend)
    backend.render_sbatch_script = lambda bundle: "#!/bin/sh\n"

    def submit_flaky(_bundle):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ComputeBackendError("scheduler temporarily unreachable")
        return ComputeSubmission(external_job_id="slurm:999", status="submitted")

    backend.submit = submit_flaky

    with pytest.raises(ConflictError, match="scheduler temporarily unreachable"):
        execution.execute_inference_run(
            db,
            object_storage,
            run_id=scope.run.id,
            backend=backend,
            work_root=tmp_path / "work",
        )

    orphans = db.query(OrphanedStorageObject).all()
    assert len(orphans) == 1
    orphan_key = orphans[0].storage_key
    assert object_storage.get_bytes(orphan_key)

    run = execution.execute_inference_run(
        db,
        object_storage,
        run_id=scope.run.id,
        backend=backend,
        work_root=tmp_path / "work",
    )

    bundle_artifact = db.get(LineageArtifact, run.metrics["bundle_artifact_id"])
    assert bundle_artifact is not None
    assert bundle_artifact.storage_key != orphan_key
    assert bundle_artifact.storage_key.startswith(
        f"projects/{run.project_id}/inference/runs/{run.id}/"
    )

    reclaimed = reclaim_orphaned_objects(
        db,
        object_storage,
        now=datetime.now(UTC) + timedelta(hours=1),
    )
    db.commit()
    assert reclaimed.reclaimed_count == 1
    assert object_storage.get_bytes(bundle_artifact.storage_key)


def test_consecutive_remote_finalization_log_uploads_use_distinct_keys_without_orphan_collision(
    db, object_storage, tmp_path, monkeypatch
):
    scope, inference_result = _scope_and_result(db, object_storage, tmp_path)
    original_register = execution.register_stored_artifact
    failed_once = False

    def fail_log_artifact_registration(*args, **kwargs):
        nonlocal failed_once
        if kwargs.get("artifact_type") == "inference_log" and not failed_once:
            failed_once = True
            raise RuntimeError("transient DB error after infer.log upload")
        return original_register(*args, **kwargs)

    monkeypatch.setattr(execution, "register_stored_artifact", fail_log_artifact_registration)
    with pytest.raises(RuntimeError, match="transient DB error after infer.log upload"):
        _finalize(db, object_storage, tmp_path, scope, inference_result)

    prior_orphan_keys = {entry.storage_key for entry in db.query(OrphanedStorageObject).all()}
    assert len(prior_orphan_keys) == 2
    for key in prior_orphan_keys:
        assert object_storage.get_bytes(key)

    run = _finalize(db, object_storage, tmp_path, scope, inference_result)
    log_artifact = db.get(LineageArtifact, run.metrics["inference_log_artifact_id"])
    diag_artifact = db.get(LineageArtifact, run.diagnostics_artifact_id)
    assert log_artifact is not None
    assert diag_artifact is not None
    assert log_artifact.storage_key not in prior_orphan_keys
    assert diag_artifact.storage_key not in prior_orphan_keys

    reclaimed = reclaim_orphaned_objects(
        db,
        object_storage,
        now=datetime.now(UTC) + timedelta(hours=1),
    )
    db.commit()
    assert reclaimed.reclaimed_count == 2
    assert object_storage.get_bytes(log_artifact.storage_key)
    assert object_storage.get_bytes(diag_artifact.storage_key)


def test_consecutive_remote_cleanup_scheduler_log_uploads_use_distinct_keys(
    db, object_storage, monkeypatch
):
    scope = _inference_scope(db, run_status="failed")
    scope.run.compute_profile.backend = "ssh_slurm"
    scope.run.completed_at = datetime.now(UTC) - timedelta(days=8)
    db.commit()

    backend = object.__new__(SSHSlurmComputeBackend)
    backend.collect_scheduler_logs = lambda *, job_key, output_root: (
        output_root / "scheduler.stderr"
    ).write_text("worker failed")
    backend.cleanup_job_directory = lambda _key: None
    backend.cleanup_expired_base_models = lambda: None
    monkeypatch.setattr(remote_cleanup, "build_compute_backend", lambda _: backend)

    original_register = remote_cleanup.register_stored_artifact
    failed_once = False

    def fail_scheduler_log_registration(*args, **kwargs):
        nonlocal failed_once
        if kwargs.get("artifact_type") == "inference_scheduler_log" and not failed_once:
            failed_once = True
            raise RuntimeError("transient DB error after scheduler.log upload")
        return original_register(*args, **kwargs)

    monkeypatch.setattr(
        remote_cleanup, "register_stored_artifact", fail_scheduler_log_registration
    )
    assert remote_cleanup.cleanup_remote_inference_jobs(db, object_storage) == 0

    orphans = db.query(OrphanedStorageObject).all()
    assert len(orphans) == 1
    orphan_key = orphans[0].storage_key
    assert object_storage.get_bytes(orphan_key)

    assert remote_cleanup.cleanup_remote_inference_jobs(db, object_storage) == 1
    db.expire(scope.run)
    scheduler_artifact = db.get(LineageArtifact, scope.run.metrics["scheduler_log_artifact_id"])
    assert scheduler_artifact is not None
    assert scheduler_artifact.storage_key != orphan_key

    reclaimed = reclaim_orphaned_objects(
        db,
        object_storage,
        now=datetime.now(UTC) + timedelta(hours=1),
    )
    db.commit()
    assert reclaimed.reclaimed_count == 1
    assert b"worker failed" in object_storage.get_bytes(scheduler_artifact.storage_key)