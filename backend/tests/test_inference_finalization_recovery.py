from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import event
from test_inference_candidate_queries import _inference_scope
from test_inference_execution import (
    DECODER_CONFIG,
    ONE_HOT,
    WINDOW_CONFIG,
    _candidates,
    _finalize,
    _RemoteResultBackend,
    _runner_result,
    _sentence_scorer_checkpoint,
)

from al_medlit.core.exceptions import ConflictError
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.schemas import DocumentCreate
from al_medlit.evidence.models import EvidenceTarget, EvidenceTargetVersion
from al_medlit.inference import execution, service
from al_medlit.inference.models import InferenceRun, InferenceWindow
from al_medlit.lineage.models import CorpusSnapshotDocument, LineageArtifact
from al_medlit.storage_reclaim.models import OrphanedStorageObject
from al_medlit.storage_reclaim.service import reclaim_orphaned_objects
from al_medlit.training import remote_cleanup
from al_medlit.training.compute.base import ComputeBackendError, ComputeSubmission, JobState
from al_medlit.training.compute.slurm import SSHSlurmComputeBackend
from al_medlit.training.models import ComputeProfile
from al_medlit.training.runner import RESULT_SCHEMA_VERSION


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

    assert (
        remote_cleanup.cleanup_remote_inference_jobs(
            db,
            object_storage,
            now=datetime.now(UTC) + timedelta(hours=2),
        )
        == 1
    )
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


def _install_lock_and_tx_observer(db):
    session_cls = type(db)
    engine = db.get_bind()
    tx_locks: list[str] = []
    tx_sequences: list[list[str]] = []
    queries_in_tx = 0

    def _on_orm_execute(execute_state):
        stmt = execute_state.statement
        if getattr(stmt, "_for_update_arg", None) is not None:
            for table in stmt.get_final_froms():
                name = getattr(table, "name", str(table))
                tx_locks.append(name)

    def _on_cursor_execute(_conn, _cursor, _statement, _parameters, _context, _executemany):
        nonlocal queries_in_tx
        queries_in_tx += 1

    def _reset_tx(_session, *_args):
        nonlocal queries_in_tx
        if tx_locks:
            tx_sequences.append(list(tx_locks))
            tx_locks.clear()
        queries_in_tx = 0

    event.listen(session_cls, "do_orm_execute", _on_orm_execute)
    event.listen(engine, "before_cursor_execute", _on_cursor_execute)
    event.listen(session_cls, "after_commit", _reset_tx)
    event.listen(session_cls, "after_rollback", _reset_tx)

    def assert_no_locks_or_open_tx(stage: str) -> None:
        assert not db.in_transaction(), f"DB transaction still open during {stage}"
        assert tx_locks == [], f"FOR UPDATE locks held during {stage}: {tx_locks}"
        assert queries_in_tx == 0, f"Unclosed queries during {stage}: {queries_in_tx}"

    def assert_canonical_project_before_run() -> None:
        all_sequences = [*tx_sequences, *([list(tx_locks)] if tx_locks else [])]
        for seq in all_sequences:
            if "projects" in seq and "inference_runs" in seq:
                assert seq.index("projects") < seq.index("inference_runs"), (
                    f"InferenceRun FOR UPDATE acquired before Project FOR UPDATE: {seq}"
                )

    def cleanup() -> None:
        event.remove(session_cls, "do_orm_execute", _on_orm_execute)
        event.remove(engine, "before_cursor_execute", _on_cursor_execute)
        event.remove(session_cls, "after_commit", _reset_tx)
        event.remove(session_cls, "after_rollback", _reset_tx)

    return SimpleNamespace(
        tx_sequences=tx_sequences,
        tx_locks=tx_locks,
        assert_no_locks_or_open_tx=assert_no_locks_or_open_tx,
        assert_canonical_project_before_run=assert_canonical_project_before_run,
        cleanup=cleanup,
    )


def test_remote_finalization_rejects_empty_windows_and_marks_failed(
    db, object_storage, tmp_path
):
    scope, inference_result = _scope_and_result(db, object_storage, tmp_path)
    inference_result["windows"] = []

    with pytest.raises(ConflictError, match="windows"):
        _finalize(db, object_storage, tmp_path, scope, inference_result)

    db.expire_all()
    run = db.get(InferenceRun, scope.run.id)
    assert run.status == "failed"
    assert run.completed_at is not None
    assert run.failure_reason
    assert _candidates(db, run.id) == []
    assert _artifact_count(db, run, "inference_diagnostics") == 0
    assert _artifact_count(db, run, "inference_log") == 0


def test_remote_finalization_rejects_missing_scope_and_marks_failed(
    db, object_storage, tmp_path
):
    scope, inference_result = _scope_and_result(db, object_storage, tmp_path)
    second_doc = corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=scope.project.id,
            text="First sentence. Second sentence.",
        ),
    )
    db.add(
        CorpusSnapshotDocument(
            snapshot_id=scope.run.corpus_snapshot_id,
            document_id=second_doc.id,
            structure_version_id=second_doc.active_structure_version_id,
            split="inference",
            group_key=str(second_doc.id),
            source_hash="d" * 64,
        )
    )
    db.commit()

    with pytest.raises(ConflictError, match="scope"):
        _finalize(db, object_storage, tmp_path, scope, inference_result)

    db.expire_all()
    run = db.get(InferenceRun, scope.run.id)
    assert run.status == "failed"
    assert run.completed_at is not None
    assert run.failure_reason
    assert _candidates(db, run.id) == []
    assert db.query(InferenceWindow).filter(InferenceWindow.run_id == run.id).count() == 0
    assert _artifact_count(db, run, "inference_diagnostics") == 0
    assert _artifact_count(db, run, "inference_log") == 0


@pytest.mark.parametrize("kind", ["missing_fk", "foreign_scope"])
def test_remote_finalization_rejects_invalid_foreign_ids_and_marks_failed(
    db, object_storage, tmp_path, kind
):
    scope, inference_result = _scope_and_result(db, object_storage, tmp_path)
    if kind == "missing_fk":
        inference_result["windows"][0]["document_id"] = 999999
        inference_result["windows"][0]["target_version_id"] = 999999
    else:
        other_doc = corpus_service.create_document(
            db,
            DocumentCreate(
                project_id=scope.project.id,
                text="Foreign doc sentence one. Foreign doc sentence two.",
            ),
        )
        other_target = EvidenceTarget(
            project_id=scope.project.id,
            task_id=scope.target_version.target.task_id,
            key="other-target",
            name="Other",
            is_active=True,
            created_by_user_id=scope.user.id,
        )
        db.add(other_target)
        db.flush()
        other_tv = EvidenceTargetVersion(
            target_id=other_target.id,
            version_number=1,
            text="Other question?",
            created_by_user_id=scope.user.id,
        )
        db.add(other_tv)
        db.commit()
        inference_result["windows"][0]["document_id"] = other_doc.id
        inference_result["windows"][0]["structure_version_id"] = (
            other_doc.active_structure_version_id
        )
        inference_result["windows"][0]["target_version_id"] = other_tv.id

    with pytest.raises(ConflictError):
        _finalize(db, object_storage, tmp_path, scope, inference_result)

    db.expire_all()
    run = db.get(InferenceRun, scope.run.id)
    assert run.status == "failed"
    assert run.completed_at is not None
    assert run.failure_reason
    assert _candidates(db, run.id) == []
    assert db.query(InferenceWindow).filter(InferenceWindow.run_id == run.id).count() == 0
    assert _artifact_count(db, run, "inference_diagnostics") == 0
    assert _artifact_count(db, run, "inference_log") == 0


def test_remote_finalization_rejects_missing_infer_log_before_scheduler_append(
    db, object_storage, tmp_path
):
    scope, inference_result = _scope_and_result(db, object_storage, tmp_path)

    class MissingInferLogBackend(_RemoteResultBackend):
        def collect_outputs(self, *, job_key, output_root, limits):
            (output_root / "inference-result.json").write_text(
                __import__("json").dumps(self.inference_result),
                encoding="utf-8",
            )
            (output_root / "artifact-manifest.json").write_text(
                __import__("json").dumps(
                    {
                        "schema_version": RESULT_SCHEMA_VERSION,
                        "kind": "inference",
                        "job_key": f"inference:{self.run_id}",
                        "status": "succeeded",
                        "files": {},
                    }
                ),
                encoding="utf-8",
            )

        def collect_scheduler_logs(self, *, job_key, output_root):
            (output_root / "scheduler.stdout").write_text("slurm stdout\n", encoding="utf-8")
            (output_root / "scheduler.stderr").write_text("slurm stderr\n", encoding="utf-8")

    with pytest.raises(ConflictError, match="infer\\.log"):
        execution.finalize_remote_inference(
            db,
            object_storage,
            run_id=scope.run.id,
            backend=MissingInferLogBackend(scope.run.id, inference_result),
            work_root=tmp_path / "work",
        )

    db.expire_all()
    run = db.get(InferenceRun, scope.run.id)
    assert run.status == "failed"
    assert _candidates(db, run.id) == []
    assert _artifact_count(db, run, "inference_diagnostics") == 0
    assert _artifact_count(db, run, "inference_log") == 0


def test_execute_inference_run_holds_no_locks_during_io_and_orders_project_before_run(
    db, object_storage, tmp_path, monkeypatch
):
    scope, inference_result = _scope_and_result(
        db, object_storage, tmp_path, run_status="queued"
    )
    scope.run.compute_profile.backend = "ssh_slurm"
    scope.run.window_config = WINDOW_CONFIG
    scope.run.metrics = {}
    db.commit()

    observer = _install_lock_and_tx_observer(db)
    try:
        orig_download = object_storage.download_file
        orig_put_file = object_storage.put_file
        orig_put_stream = object_storage.put_stream
        io_stages: list[str] = []

        def checked_download(*args, **kwargs):
            io_stages.append("download_file")
            observer.assert_no_locks_or_open_tx("storage.download_file")
            return orig_download(*args, **kwargs)

        def checked_put_file(*args, **kwargs):
            io_stages.append("put_file")
            observer.assert_no_locks_or_open_tx("storage.put_file")
            return orig_put_file(*args, **kwargs)

        def checked_put_stream(*args, **kwargs):
            io_stages.append("put_stream")
            observer.assert_no_locks_or_open_tx("storage.put_stream")
            return orig_put_stream(*args, **kwargs)

        monkeypatch.setattr(object_storage, "download_file", checked_download)
        monkeypatch.setattr(object_storage, "put_file", checked_put_file)
        monkeypatch.setattr(object_storage, "put_stream", checked_put_stream)

        backend = object.__new__(SSHSlurmComputeBackend)
        backend.render_sbatch_script = lambda bundle: "#!/bin/sh\n"

        def submit(bundle):
            io_stages.append("submit")
            observer.assert_no_locks_or_open_tx("backend.submit")
            return ComputeSubmission(external_job_id="slurm:321", status="submitted")

        def poll(external_job_id):
            io_stages.append("poll")
            observer.assert_no_locks_or_open_tx("backend.poll")
            assert external_job_id == "slurm:321"
            return JobState(status="succeeded", raw_state="COMPLETED")

        inner_result_backend = _RemoteResultBackend(scope.run.id, inference_result)

        def collect_outputs(*, job_key, output_root, limits):
            io_stages.append("collect_outputs")
            observer.assert_no_locks_or_open_tx("backend.collect_outputs")
            return inner_result_backend.collect_outputs(
                job_key=job_key, output_root=output_root, limits=limits
            )

        def collect_scheduler_logs(*, job_key, output_root):
            io_stages.append("collect_scheduler_logs")
            observer.assert_no_locks_or_open_tx("backend.collect_scheduler_logs")
            return inner_result_backend.collect_scheduler_logs(
                job_key=job_key, output_root=output_root
            )

        backend.submit = submit
        backend.poll = poll
        backend.collect_outputs = collect_outputs
        backend.collect_scheduler_logs = collect_scheduler_logs

        run = execution.execute_inference_run(
            db,
            object_storage,
            run_id=scope.run.id,
            backend=backend,
            work_root=tmp_path / "work",
        )
        assert run.status == "submitted"

        run = execution.execute_inference_run(
            db,
            object_storage,
            run_id=scope.run.id,
            backend=backend,
            work_root=tmp_path / "work",
        )
        assert run.status == "succeeded"
        assert {
            "download_file",
            "put_file",
            "submit",
            "poll",
            "collect_outputs",
            "collect_scheduler_logs",
            "put_stream",
        }.issubset(io_stages)
        assert any(
            "projects" in seq and "inference_runs" in seq
            for seq in observer.tx_sequences
        )
        observer.assert_canonical_project_before_run()
    finally:
        observer.cleanup()


def test_execute_local_inference_holds_no_locks_during_io_and_orders_project_before_run(
    db, object_storage, tmp_path, monkeypatch
):
    import zipfile

    from al_medlit.training.windowing import EvidenceBlockWindowBuilder

    archive = tmp_path / "checkpoint.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("checkpoint/model.json", "{}")
    scope = _inference_scope(
        db,
        checkpoint_object=object_storage.put_file(
            "checkpoints/synthetic.zip",
            archive,
            content_type="application/zip",
        ),
        window_config=WINDOW_CONFIG,
        decoder_config=DECODER_CONFIG,
        run_status="queued",
        with_window=False,
    )

    observer = _install_lock_and_tx_observer(db)
    try:
        orig_download = object_storage.download_file
        orig_put_stream = object_storage.put_stream
        orig_window_build = EvidenceBlockWindowBuilder.build
        orig_synthetic_logits = execution.synthetic_logits
        orig_aggregate = execution.aggregate_window_logits
        orig_decode = execution.decode_evidence_blocks
        stages: list[str] = []

        def checked_download(*args, **kwargs):
            stages.append("download_file")
            observer.assert_no_locks_or_open_tx("local storage.download_file")
            return orig_download(*args, **kwargs)

        def checked_window_build(self, *args, **kwargs):
            stages.append("window_build")
            observer.assert_no_locks_or_open_tx("local window_build")
            return orig_window_build(self, *args, **kwargs)

        def checked_synthetic_logits(*args, **kwargs):
            if "model_inference" not in stages:
                stages.append("model_inference")
            observer.assert_no_locks_or_open_tx("local model_inference")
            return orig_synthetic_logits(*args, **kwargs)

        def checked_aggregate(*args, **kwargs):
            stages.append("aggregate")
            observer.assert_no_locks_or_open_tx("local aggregate_window_logits")
            return orig_aggregate(*args, **kwargs)

        def checked_decode(*args, **kwargs):
            stages.append("decode")
            observer.assert_no_locks_or_open_tx("local decode_evidence_blocks")
            return orig_decode(*args, **kwargs)

        def checked_put_stream(*args, **kwargs):
            stages.append("put_stream")
            observer.assert_no_locks_or_open_tx("local storage.put_stream")
            return orig_put_stream(*args, **kwargs)

        monkeypatch.setattr(object_storage, "download_file", checked_download)
        monkeypatch.setattr(EvidenceBlockWindowBuilder, "build", checked_window_build)
        monkeypatch.setattr(execution, "synthetic_logits", checked_synthetic_logits)
        monkeypatch.setattr(execution, "aggregate_window_logits", checked_aggregate)
        monkeypatch.setattr(execution, "decode_evidence_blocks", checked_decode)
        monkeypatch.setattr(object_storage, "put_stream", checked_put_stream)

        run = execution.execute_local_inference(
            db,
            object_storage,
            run_id=scope.run.id,
            work_root=tmp_path / "work",
        )
        assert run.status == "succeeded"
        assert stages == [
            "download_file",
            "window_build",
            "model_inference",
            "aggregate",
            "decode",
            "put_stream",
        ]
        assert any(
            "projects" in seq and "inference_runs" in seq
            for seq in observer.tx_sequences
        )
        observer.assert_canonical_project_before_run()
    finally:
        observer.cleanup()


@pytest.mark.parametrize("race_mode", ["cancel", "duplicate_submit"])
def test_execute_inference_run_submission_handles_concurrent_races(
    db, testing_session_factory, object_storage, tmp_path, race_mode
):
    scope, _ = _scope_and_result(db, object_storage, tmp_path, run_status="queued")
    scope.run.compute_profile.backend = "ssh_slurm"
    scope.run.window_config = WINDOW_CONFIG
    scope.run.metrics = {}
    db.commit()
    run_id = scope.run.id

    cancelled_remote: list[str] = []
    backend = object.__new__(SSHSlurmComputeBackend)
    backend.render_sbatch_script = lambda bundle: "#!/bin/sh\n"
    backend.cancel = lambda job_id: (
        cancelled_remote.append(job_id) or JobState(status="cancelled", raw_state="CANCELLED")
    )

    def submit(_bundle):
        with testing_session_factory() as other:
            other_run = other.get(InferenceRun, run_id)
            if race_mode == "cancel":
                other_run.status = "cancelled"
                other_run.completed_at = datetime.now(UTC)
            else:
                other_run.status = "submitted"
                other_run.external_job_id = "slurm:888"
            other.commit()
        return ComputeSubmission(external_job_id="slurm:888", status="submitted")

    backend.submit = submit

    result = execution.execute_inference_run(
        db,
        object_storage,
        run_id=run_id,
        backend=backend,
        work_root=tmp_path / "work",
    )

    orphans = db.query(OrphanedStorageObject).all()
    assert len(orphans) == 1
    if race_mode == "cancel":
        assert result.status == "cancelled"
        assert cancelled_remote == ["slurm:888"]
    else:
        assert result.status == "submitted"
        assert result.external_job_id == "slurm:888"
        assert cancelled_remote == []


def test_remote_cleanup_performs_zero_db_queries_during_ssh_and_s3(
    db, object_storage, tmp_path, monkeypatch
):
    scope1 = _inference_scope(db, run_status="failed")
    known_hosts = tmp_path / "known_hosts"
    known_hosts.write_text("cluster.example.org ssh-ed25519 AAAA\n", encoding="utf-8")
    slurm_config = {
        "site_profile": "generic",
        "host": "cluster.example.org",
        "username": "researcher",
        "known_hosts_file": str(known_hosts),
        "remote_root": "/scratch/al-medlit",
        "resources": {"account": "project-1", "partition": "gpu"},
        "apptainer_image": "/images/al-medlit.sif",
        "apptainer_module": "apptainer/1.3.6",
    }
    scope1.run.compute_profile.backend = "ssh_slurm"
    scope1.run.compute_profile.config = slurm_config
    scope1.run.completed_at = datetime.now(UTC) - timedelta(days=8)

    profile2 = ComputeProfile(
        project_id=scope1.project.id,
        name="second-slurm",
        backend="ssh_slurm",
        config=slurm_config,
        status="active",
        created_by_user_id=scope1.user.id,
    )
    db.add(profile2)
    db.flush()
    run2 = InferenceRun(
        project_id=scope1.project.id,
        corpus_snapshot_id=scope1.run.corpus_snapshot_id,
        checkpoint_id=scope1.run.checkpoint_id,
        compute_profile_id=profile2.id,
        name="Second run",
        target_version_ids=scope1.run.target_version_ids,
        window_config={},
        decoder_config={},
        status="failed",
        idempotency_key="second-cleanup-run",
        created_by_user_id=scope1.user.id,
        completed_at=datetime.now(UTC) - timedelta(days=9),
    )
    db.add(run2)
    db.commit()

    engine = db.get_bind()
    recording = False
    recorded_queries: list[str] = []

    def on_query(_conn, _cursor, statement, _params, _context, _executemany):
        if recording:
            recorded_queries.append(statement)

    event.listen(engine, "before_cursor_execute", on_query)
    orig_put_stream = object_storage.put_stream
    external_calls: list[str] = []

    def checked_collect(self, *, job_key, output_root):
        assert not db.in_transaction()
        external_calls.append(f"collect:{job_key}")
        (output_root / "scheduler.stderr").write_text("failed log", encoding="utf-8")

    def checked_cleanup_dir(self, job_key):
        assert not db.in_transaction()
        external_calls.append(f"cleanup_dir:{job_key}")

    def checked_cleanup_cache(self):
        assert not db.in_transaction()
        external_calls.append("cleanup_cache")

    def checked_put_stream(*args, **kwargs):
        assert not db.in_transaction()
        external_calls.append("put_stream")
        return orig_put_stream(*args, **kwargs)

    orig_build_backend = remote_cleanup.build_compute_backend

    def checked_build_backend(profile):
        nonlocal recording
        assert not db.in_transaction()
        recording = True
        try:
            return orig_build_backend(profile)
        finally:
            recording = False

    monkeypatch.setattr(remote_cleanup, "build_compute_backend", checked_build_backend)
    monkeypatch.setattr(SSHSlurmComputeBackend, "collect_scheduler_logs", checked_collect)
    monkeypatch.setattr(SSHSlurmComputeBackend, "cleanup_job_directory", checked_cleanup_dir)
    monkeypatch.setattr(
        SSHSlurmComputeBackend, "cleanup_expired_base_models", checked_cleanup_cache
    )
    monkeypatch.setattr(object_storage, "put_stream", checked_put_stream)

    def wrapped_collect(self, *, job_key, output_root):
        nonlocal recording
        recording = True
        try:
            return checked_collect(self, job_key=job_key, output_root=output_root)
        finally:
            recording = False

    def wrapped_cleanup_dir(self, job_key):
        nonlocal recording
        recording = True
        try:
            return checked_cleanup_dir(self, job_key)
        finally:
            recording = False

    def wrapped_cleanup_cache(self):
        nonlocal recording
        recording = True
        try:
            return checked_cleanup_cache(self)
        finally:
            recording = False

    def wrapped_put_stream(*args, **kwargs):
        nonlocal recording
        recording = True
        try:
            return checked_put_stream(*args, **kwargs)
        finally:
            recording = False

    monkeypatch.setattr(SSHSlurmComputeBackend, "collect_scheduler_logs", wrapped_collect)
    monkeypatch.setattr(SSHSlurmComputeBackend, "cleanup_job_directory", wrapped_cleanup_dir)
    monkeypatch.setattr(
        SSHSlurmComputeBackend, "cleanup_expired_base_models", wrapped_cleanup_cache
    )
    monkeypatch.setattr(object_storage, "put_stream", wrapped_put_stream)

    try:
        cleaned = remote_cleanup.cleanup_remote_inference_jobs(db, object_storage)
    finally:
        event.remove(engine, "before_cursor_execute", on_query)

    assert cleaned == 2
    assert recorded_queries == [], f"Unexpected DB queries during SSH/S3: {recorded_queries}"
    assert f"collect:inference-{scope1.run.id}" in external_calls
    assert f"collect:inference-{run2.id}" in external_calls
    assert external_calls.count("cleanup_cache") == 2