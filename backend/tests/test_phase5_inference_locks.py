"""Phase 5 regression tests: release InferenceRun row locks across remote backend I/O."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session
from test_inference_candidate_queries import _inference_scope

from al_medlit.inference import service
from al_medlit.inference.models import InferenceRun
from al_medlit.training.compute.base import ComputeSubmission, JobBundle, JobState


class _LockTrace:
    """Record FOR UPDATE lock acquisitions, transaction boundaries, and remote I/O calls."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.events: list[str] = []
        self._listeners = (
            (db, "do_orm_execute", self._on_execute),
            (db, "after_commit", self._on_commit),
            (db, "after_rollback", self._on_rollback),
        )
        for target, name, fn in self._listeners:
            event.listen(target, name, fn)

    def _on_execute(self, orm_execute_state) -> None:
        try:
            sql = str(orm_execute_state.statement.compile(dialect=postgresql.dialect()))
        except Exception:
            return
        if "FOR UPDATE" in sql or "FOR SHARE" in sql:
            match = re.search(r"FROM (\w+)", sql)
            table = match.group(1) if match else "unknown"
            self.events.append(f"LOCK {table}")

    def _on_commit(self, _session) -> None:
        self.events.append("COMMIT")

    def _on_rollback(self, _session) -> None:
        self.events.append("ROLLBACK")

    def close(self) -> None:
        for target, name, fn in self._listeners:
            event.remove(target, name, fn)


def _remote_run(
    db: Session,
    *,
    status: str = "queued",
    external_job_id: str | None = None,
) -> InferenceRun:
    scope = _inference_scope(db, run_status=status)
    scope.run.compute_profile.backend = "ssh_slurm"
    scope.run.external_job_id = external_job_id
    db.commit()
    return scope.run


def test_submit_inference_run_releases_transaction_and_locks_during_remote_submit(
    db: Session,
    tmp_path,
) -> None:
    run = _remote_run(db, status="queued", external_job_id=None)
    run_id = run.id
    trace = _LockTrace(db)
    observed_in_tx: list[bool] = []

    class Backend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            observed_in_tx.append(db.in_transaction())
            trace.events.append("IO submit")
            return ComputeSubmission(
                external_job_id="slurm:101",
                status="submitted",
                metadata={"partition": "gpu"},
            )

        def poll(self, external_job_id: str) -> JobState:
            raise AssertionError("poll should not be called")

        def cancel(self, external_job_id: str) -> JobState:
            raise AssertionError("cancel should not be called")

    bundle = JobBundle(job_key=f"inference:{run_id}", command=("true",), local_bundle_path=tmp_path)
    try:
        updated = service.submit_inference_run(
            db,
            run_id=run_id,
            bundle=bundle,
            backend=Backend(),
        )
    finally:
        trace.close()

    assert observed_in_tx == [False]
    io_idx = trace.events.index("IO submit")
    lock_indices = [idx for idx, item in enumerate(trace.events) if item == "LOCK inference_runs"]
    assert lock_indices and all(idx > io_idx for idx in lock_indices), trace.events
    assert updated.external_job_id == "slurm:101"
    assert updated.status == "submitted"
    assert updated.metrics["compute_submission"] == {"partition": "gpu"}


def test_submit_inference_run_rechecks_concurrent_external_job_id_and_cancels_duplicate(
    db: Session,
    testing_session_factory,
    tmp_path,
) -> None:
    run = _remote_run(db, status="queued", external_job_id=None)
    run_id = run.id
    observed_in_tx: list[bool] = []
    cancelled_jobs: list[str] = []

    class Backend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            observed_in_tx.append(db.in_transaction())
            with testing_session_factory() as other:
                other_run = other.get(InferenceRun, run_id)
                other_run.external_job_id = "slurm:winner"
                other_run.status = "submitted"
                other.commit()
            return ComputeSubmission(external_job_id="slurm:loser", status="submitted")

        def poll(self, external_job_id: str) -> JobState:
            raise AssertionError("poll should not be called")

        def cancel(self, external_job_id: str) -> JobState:
            cancelled_jobs.append(external_job_id)
            return JobState(status="cancelled", raw_state="CANCELLED")

    bundle = JobBundle(job_key=f"inference:{run_id}", command=("true",), local_bundle_path=tmp_path)
    result = service.submit_inference_run(
        db,
        run_id=run_id,
        bundle=bundle,
        backend=Backend(),
    )

    assert observed_in_tx == [False]
    assert result.external_job_id == "slurm:winner"
    assert result.status == "submitted"
    assert cancelled_jobs == ["slurm:loser"]


def test_submit_inference_run_rechecks_concurrent_cancel_without_overwriting_terminal_status(
    db: Session,
    testing_session_factory,
    tmp_path,
) -> None:
    run = _remote_run(db, status="queued", external_job_id=None)
    run_id = run.id
    observed_in_tx: list[bool] = []
    cancelled_jobs: list[str] = []

    class Backend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            observed_in_tx.append(db.in_transaction())
            with testing_session_factory() as other:
                other_run = other.get(InferenceRun, run_id)
                other_run.status = "cancelled"
                other_run.completed_at = datetime.now(UTC)
                other.commit()
            return ComputeSubmission(external_job_id="slurm:orphan", status="submitted")

        def poll(self, external_job_id: str) -> JobState:
            raise AssertionError("poll should not be called")

        def cancel(self, external_job_id: str) -> JobState:
            cancelled_jobs.append(external_job_id)
            return JobState(status="cancelled", raw_state="CANCELLED")

    bundle = JobBundle(job_key=f"inference:{run_id}", command=("true",), local_bundle_path=tmp_path)
    result = service.submit_inference_run(
        db,
        run_id=run_id,
        bundle=bundle,
        backend=Backend(),
    )

    assert observed_in_tx == [False]
    assert result.status == "cancelled"
    assert result.external_job_id is None
    assert cancelled_jobs == ["slurm:orphan"]


def test_reconcile_inference_run_releases_lock_during_poll(db: Session) -> None:
    run = _remote_run(db, status="submitted", external_job_id="slurm:201")
    run_id = run.id
    trace = _LockTrace(db)
    observed_in_tx: list[bool] = []

    class SucceedingPollBackend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            raise AssertionError("submit should not be called")

        def poll(self, external_job_id: str) -> JobState:
            assert external_job_id == "slurm:201"
            observed_in_tx.append(db.in_transaction())
            trace.events.append("IO poll")
            return JobState(status="succeeded", raw_state="COMPLETED", exit_code=0)

        def cancel(self, external_job_id: str) -> JobState:
            raise AssertionError("cancel should not be called")

    try:
        reconciled = service.reconcile_inference_run(
            db,
            run_id=run_id,
            backend=SucceedingPollBackend(),
        )
    finally:
        trace.close()

    assert observed_in_tx == [False]
    io_idx = trace.events.index("IO poll")
    lock_indices = [idx for idx, item in enumerate(trace.events) if item == "LOCK inference_runs"]
    assert lock_indices and all(idx > io_idx for idx in lock_indices), trace.events
    assert reconciled.status == "running"
    assert reconciled.completed_at is None
    assert reconciled.metrics["remote_result_ready"] is True


def test_reconcile_inference_run_preserves_concurrent_terminal_transition(
    db: Session,
    testing_session_factory,
) -> None:
    raced_run = _remote_run(db, status="running", external_job_id="slurm:202")
    raced_id = raced_run.id
    raced_in_tx: list[bool] = []
    cancelled_at = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)

    class RacedPollBackend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            raise AssertionError("submit should not be called")

        def poll(self, external_job_id: str) -> JobState:
            assert external_job_id == "slurm:202"
            raced_in_tx.append(db.in_transaction())
            with testing_session_factory() as other:
                other_run = other.get(InferenceRun, raced_id)
                other_run.status = "cancelled"
                other_run.completed_at = cancelled_at
                other.commit()
            return JobState(status="running", raw_state="RUNNING")

        def cancel(self, external_job_id: str) -> JobState:
            raise AssertionError("cancel should not be called")

    raced_result = service.reconcile_inference_run(
        db,
        run_id=raced_id,
        backend=RacedPollBackend(),
    )

    assert raced_in_tx == [False]
    assert raced_result.status == "cancelled"
    assert raced_result.completed_at is not None


def test_cancel_inference_run_releases_lock_during_remote_cancel(db: Session) -> None:
    run = _remote_run(db, status="running", external_job_id="slurm:301")
    run_id = run.id
    trace = _LockTrace(db)
    observed_in_tx: list[bool] = []

    class CancelBackend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            raise AssertionError("submit should not be called")

        def poll(self, external_job_id: str) -> JobState:
            raise AssertionError("poll should not be called")

        def cancel(self, external_job_id: str) -> JobState:
            assert external_job_id == "slurm:301"
            observed_in_tx.append(db.in_transaction())
            trace.events.append("IO cancel")
            return JobState(status="cancelled", raw_state="CANCELLED")

    try:
        cancelled = service.cancel_inference_run(db, run_id, backend=CancelBackend())
    finally:
        trace.close()

    assert observed_in_tx == [False]
    io_idx = trace.events.index("IO cancel")
    lock_indices = [idx for idx, item in enumerate(trace.events) if item == "LOCK inference_runs"]
    assert lock_indices and all(idx > io_idx for idx in lock_indices), trace.events
    assert cancelled.status == "cancelled"
    assert cancelled.completed_at is not None


def test_cancel_inference_run_preserves_concurrent_terminal_transition(
    db: Session,
    testing_session_factory,
) -> None:
    raced_run = _remote_run(db, status="running", external_job_id="slurm:302")
    raced_id = raced_run.id
    raced_in_tx: list[bool] = []

    class RacedCancelBackend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            raise AssertionError("submit should not be called")

        def poll(self, external_job_id: str) -> JobState:
            raise AssertionError("poll should not be called")

        def cancel(self, external_job_id: str) -> JobState:
            assert external_job_id == "slurm:302"
            raced_in_tx.append(db.in_transaction())
            with testing_session_factory() as other:
                other_run = other.get(InferenceRun, raced_id)
                other_run.status = "succeeded"
                other_run.completed_at = datetime.now(UTC)
                other.commit()
            return JobState(status="cancelled", raw_state="CANCELLED")

    raced_result = service.cancel_inference_run(db, raced_id, backend=RacedCancelBackend())

    assert raced_in_tx == [False]
    assert raced_result.status == "succeeded"
    assert raced_result.completed_at is not None


def test_cancel_inference_run_releases_lock_if_submit_assigns_job_id_before_lock(
    db: Session,
    testing_session_factory,
    monkeypatch,
) -> None:
    queued_run = _remote_run(db, status="queued", external_job_id=None)
    queued_id = queued_run.id
    late_cancelled_jobs: list[str] = []
    late_in_tx: list[bool] = []
    original_lock = service.lock_inference_run
    injected = {"done": False}

    def lock_after_concurrent_submit(session: Session, target_run_id: int) -> InferenceRun:
        if target_run_id == queued_id and not injected["done"]:
            injected["done"] = True
            with testing_session_factory() as other:
                other_run = other.get(InferenceRun, queued_id)
                other_run.status = "submitted"
                other_run.external_job_id = "slurm:raced"
                other.commit()
        return original_lock(session, target_run_id)

    monkeypatch.setattr(service, "lock_inference_run", lock_after_concurrent_submit)

    class LateSubmitCancelBackend:
        key = "ssh_slurm"

        def submit(self, bundle: JobBundle) -> ComputeSubmission:
            raise AssertionError("submit should not be called")

        def poll(self, external_job_id: str) -> JobState:
            raise AssertionError("poll should not be called")

        def cancel(self, external_job_id: str) -> JobState:
            late_in_tx.append(db.in_transaction())
            late_cancelled_jobs.append(external_job_id)
            return JobState(status="cancelled", raw_state="CANCELLED")

    late_result = service.cancel_inference_run(db, queued_id, backend=LateSubmitCancelBackend())

    assert late_in_tx == [False]
    assert late_cancelled_jobs == ["slurm:raced"]
    assert late_result.status == "cancelled"
    assert late_result.external_job_id == "slurm:raced"
