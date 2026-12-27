"""Celery entry points for durable training orchestration."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Event, Thread

from al_medlit.celery_app import app
from al_medlit.core.database import SessionLocal, register_models
from al_medlit.core.exceptions import ValidationError
from al_medlit.core.storage import ObjectStorageError, get_object_storage
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.model_artifacts import service as artifact_service
from al_medlit.model_artifacts.models import ArtifactStorageReservation
from al_medlit.storage_reclaim.service import reclaim_orphaned_objects
from al_medlit.training.runtime_profiles import runtime_queue_for_environment_class

logger = logging.getLogger(__name__)
FEEDBACK_SCORING_HEARTBEAT_INTERVAL_SECONDS = 30.0
_MAX_GC_BATCHES = 1000

# Ensure every ORM model is registered before any worker task triggers mapper configuration.
register_models()


@app.task(name="al_medlit.inference.cleanup_remote_jobs")
def cleanup_remote_inference_jobs_task() -> int:
    from al_medlit.training.remote_cleanup import cleanup_remote_inference_jobs

    db = SessionLocal()
    try:
        return cleanup_remote_inference_jobs(db, get_object_storage())
    finally:
        db.close()


def _feedback_scoring_heartbeat_loop(
    feedback_run_id: int,
    stop: Event,
    *,
    attempt_token: str | None = None,
) -> None:
    from al_medlit.workflow.services.feedback_scoring import (
        heartbeat_feedback_scoring_run,
    )

    while not stop.wait(FEEDBACK_SCORING_HEARTBEAT_INTERVAL_SECONDS):
        db = SessionLocal()
        try:
            if not heartbeat_feedback_scoring_run(
                db,
                feedback_run_id,
                attempt_token=attempt_token,
            ):
                return
        except Exception:
            db.rollback()
            logger.exception(
                "Could not renew the feedback-scoring heartbeat for run %s",
                feedback_run_id,
            )
        finally:
            db.close()


@contextmanager
def _feedback_scoring_heartbeat(
    feedback_run_id: int,
    *,
    attempt_token: str | None = None,
) -> Iterator[None]:
    stop = Event()
    thread = Thread(
        target=_feedback_scoring_heartbeat_loop,
        args=(feedback_run_id, stop),
        kwargs={"attempt_token": attempt_token},
        name=f"feedback-scoring-heartbeat-{feedback_run_id}",
        daemon=True,
    )
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


@app.task(
    name="al_medlit.training.execute_training_run",
    acks_late=True,
    reject_on_worker_lost=True,
)
def execute_training_run_task(training_run_id: int) -> int:
    from al_medlit.training.supervision import run_supervised_training

    return run_supervised_training(training_run_id)


@app.task(name="al_medlit.training.reconcile_training_runs")
def reconcile_training_runs_task() -> list[int]:
    from al_medlit.inference.execution import reconcile_stale_inference_runs
    from al_medlit.training.run_execution import reconcile_stale_training_runs

    db = SessionLocal()
    try:
        recovered = reconcile_stale_training_runs(db)
        reconcile_stale_inference_runs(db)
        return recovered
    finally:
        db.close()


@app.task(
    name="al_medlit.workflow.execute_feedback_scoring",
    acks_late=True,
    reject_on_worker_lost=True,
)
def execute_feedback_scoring_task(feedback_run_id: int) -> int:
    from al_medlit.workflow.services.feedback_scoring import (
        execute_feedback_scoring_run,
    )

    db = SessionLocal()
    try:
        run = execute_feedback_scoring_run(
            db,
            None,
            feedback_run_id=feedback_run_id,
            heartbeat_context=lambda token: _feedback_scoring_heartbeat(
                feedback_run_id,
                attempt_token=token,
            ),
        )
        return run.id
    finally:
        db.close()


@app.task(name="al_medlit.workflow.reconcile_feedback_scoring")
def reconcile_feedback_scoring_task() -> dict[str, list[int]]:
    from al_medlit.workflow.services.feedback_scoring import (
        reconcile_feedback_scoring_runs,
    )

    db = SessionLocal()
    try:
        result = reconcile_feedback_scoring_runs(db)
    finally:
        db.close()
    for feedback_run_id in result["redispatch_ids"]:
        enqueue_feedback_scoring(feedback_run_id)
    return result


@app.task(
    name="al_medlit.model_artifacts.garbage_collect",
    autoretry_for=(OSError, ObjectStorageError),
    retry_backoff=True,
    max_retries=3,
)
def garbage_collect_artifact_blobs_task(
    workspace_id: int | None = None,
    limit: int = 1000,
) -> dict[str, int]:
    """Reclaim only content-addressed blobs with no live package references."""

    db = SessionLocal()
    try:
        unregistered = artifact_service.sweep_unregistered_artifact_objects(
            db, get_object_storage(), workspace_id=workspace_id, limit=limit,
            commit_batches=True,
        )
        db.commit()
        processed_packages = 0
        after_retention_id = 0
        for _ in range(_MAX_GC_BATCHES):
            payload_result = artifact_service.garbage_collect_purged_package_payloads(
                db,
                get_object_storage(),
                workspace_id=workspace_id,
                limit=limit,
                after_retention_id=after_retention_id,
            )
            db.commit()
            processed_packages += payload_result.processed_package_count
            if (
                payload_result.processed_package_count == 0
                or payload_result.last_scanned_retention_id is None
                or payload_result.last_scanned_retention_id <= after_retention_id
            ):
                break
            after_retention_id = payload_result.last_scanned_retention_id
        scanned = 0
        deleted = 0
        reclaimed = 0
        after_blob_id = 0
        for _ in range(_MAX_GC_BATCHES):
            result = artifact_service.garbage_collect_artifact_blobs(
                db,
                get_object_storage(),
                workspace_id=workspace_id,
                limit=limit,
                after_blob_id=after_blob_id,
            )
            db.commit()
            scanned += result.scanned_blob_count
            deleted += result.deleted_blob_count
            reclaimed += result.reclaimed_bytes
            if (
                result.last_scanned_blob_id is None
                or result.last_scanned_blob_id <= after_blob_id
            ):
                break
            after_blob_id = result.last_scanned_blob_id
        return {
            "unregistered_object_count": unregistered,
            "processed_package_count": processed_packages,
            "scanned_blob_count": scanned,
            "deleted_blob_count": deleted,
            "reclaimed_bytes": reclaimed,
        }
    finally:
        db.close()


@app.task(name="al_medlit.model_artifacts.expire_reservations")
def expire_artifact_storage_reservations_task(
    workspace_limit: int = 1000,
) -> dict[str, int]:
    """Release capacity held by abandoned training launches."""

    db = SessionLocal()
    expired_count = 0
    released_bytes = 0
    effective_now = datetime.now(UTC)
    bounded_limit = min(max(workspace_limit, 1), 10_000)
    try:
        workspace_ids = [
            workspace_id
            for (workspace_id,) in (
                db.query(ArtifactStorageReservation.workspace_id)
                .filter(
                    ArtifactStorageReservation.status == "active",
                    ArtifactStorageReservation.expires_at <= effective_now,
                )
                .distinct()
                .order_by(ArtifactStorageReservation.workspace_id)
                .limit(bounded_limit)
                .all()
            )
        ]
        for workspace_id in workspace_ids:
            result = artifact_quota.expire_artifact_reservations(
                db,
                workspace_id=workspace_id,
                now=effective_now,
            )
            db.commit()
            expired_count += result.expired_count
            released_bytes += result.released_bytes
        return {
            "workspace_count": len(workspace_ids),
            "expired_count": expired_count,
            "released_bytes": released_bytes,
        }
    finally:
        db.close()


@app.task(name="al_medlit.storage.reclaim_orphaned_objects")
def reclaim_orphaned_storage_objects_task(limit: int = 200) -> dict[str, int]:
    """Retry storage deletes that were abandoned once the database had won."""

    db = SessionLocal()
    try:
        result = reclaim_orphaned_objects(
            db, get_object_storage(), limit=limit, commit_batches=True
        )
        return {
            "scanned_count": result.scanned_count,
            "reclaimed_count": result.reclaimed_count,
            "failed_count": result.failed_count,
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def enqueue_training_run(
    training_run_id: int,
    *,
    environment_class: str,
) -> None:
    try:
        queue = runtime_queue_for_environment_class(environment_class)
    except KeyError as exc:
        raise ValidationError(str(exc)) from exc
    execute_training_run_task.apply_async(args=(training_run_id,), queue=queue)


def enqueue_feedback_scoring(feedback_run_id: int) -> None:
    execute_feedback_scoring_task.apply_async(
        args=(feedback_run_id,),
        queue=runtime_queue_for_environment_class("classical-cpu"),
    )


def enqueue_artifact_garbage_collection(workspace_id: int) -> None:
    garbage_collect_artifact_blobs_task.apply_async(args=(workspace_id,), queue="control")
