"""Retain scheduler diagnostics before reclaiming completed remote inference jobs."""

import io
import logging
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from sqlalchemy import or_
from sqlalchemy.orm import Session

from al_medlit.core.storage import ObjectStorage
from al_medlit.inference.models import InferenceRun
from al_medlit.inference.service import lock_inference_run
from al_medlit.lineage.service import register_stored_artifact
from al_medlit.storage_reclaim import service as storage_reclaim_service
from al_medlit.training.compute.slurm import SSHSlurmComputeBackend
from al_medlit.training.compute_profiles import build_compute_backend
from al_medlit.training.models import ComputeProfile

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _DetachedComputeProfile:
    id: int
    backend: str
    config: dict


@dataclass(frozen=True, slots=True)
class _CleanupCandidate:
    run_id: int
    project_id: int
    created_by_user_id: int | None
    has_scheduler_log: bool
    profile: _DetachedComputeProfile


def _is_cleanup_eligible(run: InferenceRun) -> bool:
    if run.status not in {"succeeded", "failed", "cancelled"}:
        return False
    if "remote_cleanup_completed_at" in run.metrics:
        return False
    if run.status == "succeeded" and (
        run.diagnostics_artifact_id is None
        or run.metrics.get("inference_log_artifact_id") is None
    ):
        return False
    return True


def _record_orphan_safely(db: Session, storage_key: str, error: BaseException) -> None:
    try:
        if not storage_reclaim_service.storage_key_is_referenced(db, storage_key):
            storage_reclaim_service.record_orphaned_object(
                db,
                storage_key,
                origin="remote_inference_cleanup",
                error=error,
                commit=True,
            )
    except Exception:
        db.rollback()
        logger.exception("Unable to record orphan object %s", storage_key)
    finally:
        db.rollback()


def _iso_utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _record_cleanup_failure_safely(
    db: Session,
    run_id: int,
    *,
    error: BaseException,
    now: datetime,
    failure_backoff_seconds: int,
) -> None:
    try:
        run = lock_inference_run(db, run_id)
        if not _is_cleanup_eligible(run):
            db.rollback()
            return
        retry_after = now + timedelta(seconds=max(0, failure_backoff_seconds))
        failure_count = int(run.metrics.get("remote_cleanup_failure_count") or 0) + 1
        run.metrics = {
            **run.metrics,
            "remote_cleanup_failed_at": _iso_utc(now),
            "remote_cleanup_retry_after": _iso_utc(retry_after),
            "remote_cleanup_failure_count": failure_count,
            "remote_cleanup_last_error": (str(error) or type(error).__name__)[:500],
        }
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Unable to record remote cleanup backoff for run %s", run_id)
    finally:
        db.rollback()


def cleanup_remote_inference_jobs(
    db: Session,
    storage: ObjectStorage,
    *,
    limit: int = 100,
    now: datetime | None = None,
    failure_backoff_seconds: int = 3600,
) -> int:
    effective_now = now or datetime.now(UTC)
    cutoff = effective_now - timedelta(days=7)
    now_iso = _iso_utc(effective_now)
    candidates = [
        _CleanupCandidate(
            run_id=run.id,
            project_id=run.project_id,
            created_by_user_id=run.created_by_user_id,
            has_scheduler_log="scheduler_log_artifact_id" in run.metrics,
            profile=_DetachedComputeProfile(
                id=profile.id,
                backend=profile.backend,
                config=deepcopy(dict(profile.config or {})),
            ),
        )
        for run, profile in (
            db.query(InferenceRun, ComputeProfile)
            .join(ComputeProfile, ComputeProfile.id == InferenceRun.compute_profile_id)
            .filter(
                ComputeProfile.backend == "ssh_slurm",
                InferenceRun.status.in_(("succeeded", "failed", "cancelled")),
                InferenceRun.completed_at < cutoff,
                (
                    (InferenceRun.status != "succeeded")
                    | (
                        InferenceRun.diagnostics_artifact_id.is_not(None)
                        & InferenceRun.metrics["inference_log_artifact_id"].as_integer().is_not(
                            None
                        )
                    )
                ),
                InferenceRun.metrics["remote_cleanup_completed_at"].as_string().is_(None),
                or_(
                    InferenceRun.metrics["remote_cleanup_retry_after"].as_string().is_(None),
                    InferenceRun.metrics["remote_cleanup_retry_after"].as_string() <= now_iso,
                ),
            )
            .order_by(InferenceRun.completed_at.asc(), InferenceRun.id.asc())
            .limit(min(max(limit, 1), 1000))
            .all()
        )
    ]
    # End any read transaction before running external SSH/S3 calls.
    db.rollback()

    cleaned = 0
    for candidate in candidates:
        uploaded_key: str | None = None
        try:
            backend = build_compute_backend(candidate.profile)
            if not isinstance(backend, SSHSlurmComputeBackend):
                continue

            stored_log = None
            if not candidate.has_scheduler_log:
                with tempfile.TemporaryDirectory(prefix="al-medlit-scheduler-") as directory:
                    root = Path(directory)
                    backend.collect_scheduler_logs(
                        job_key=f"inference-{candidate.run_id}",
                        output_root=root,
                    )
                    logs = [
                        f"{name}\n" + (root / name).read_text(encoding="utf-8", errors="replace")
                        for name in ("scheduler.stdout", "scheduler.stderr")
                        if (root / name).is_file()
                    ]
                    if logs:
                        payload = "\n".join(logs).encode()
                        log_key = (
                            f"projects/{candidate.project_id}/inference/runs/{candidate.run_id}/"
                            f"{uuid4().hex}-scheduler.log"
                        )
                        uploaded_key = log_key
                        stored_log = storage.put_stream(
                            log_key,
                            io.BytesIO(payload),
                            length=len(payload),
                            content_type="text/plain",
                        )
                        uploaded_key = stored_log.key

            if stored_log is not None:
                run = lock_inference_run(db, candidate.run_id)
                eligible = _is_cleanup_eligible(run)
                has_scheduler_log = "scheduler_log_artifact_id" in run.metrics
                if not eligible or has_scheduler_log:
                    db.rollback()
                    if uploaded_key is not None:
                        _record_orphan_safely(
                            db,
                            uploaded_key,
                            RuntimeError("Scheduler log superseded or run no longer eligible"),
                        )
                        uploaded_key = None
                    if not eligible:
                        continue
                else:
                    artifact = register_stored_artifact(
                        db,
                        project_id=run.project_id,
                        artifact_type="inference_scheduler_log",
                        stored=stored_log,
                        manifest={"run_id": run.id},
                        created_by_user_id=(
                            candidate.created_by_user_id or run.created_by_user_id
                        ),
                    )
                    run.metrics = {**run.metrics, "scheduler_log_artifact_id": artifact.id}
                    db.commit()
                    uploaded_key = None

            backend.cleanup_job_directory(f"inference-{candidate.run_id}")

            run = lock_inference_run(db, candidate.run_id)
            if not _is_cleanup_eligible(run):
                db.rollback()
                continue
            updated_metrics = dict(run.metrics)
            updated_metrics.pop("remote_cleanup_retry_after", None)
            updated_metrics.pop("remote_cleanup_failed_at", None)
            updated_metrics.pop("remote_cleanup_last_error", None)
            updated_metrics["remote_cleanup_completed_at"] = _iso_utc(effective_now)
            run.metrics = updated_metrics
            db.commit()
            cleaned += 1
        except Exception as exc:
            db.rollback()
            if uploaded_key is not None:
                _record_orphan_safely(db, uploaded_key, exc)
            _record_cleanup_failure_safely(
                db,
                candidate.run_id,
                error=exc,
                now=effective_now,
                failure_backoff_seconds=failure_backoff_seconds,
            )
            logger.exception("Unable to clean remote inference run %s", candidate.run_id)
    detached_profiles = [
        _DetachedComputeProfile(
            id=profile.id,
            backend=profile.backend,
            config=deepcopy(dict(profile.config or {})),
        )
        for profile in (
            db.query(ComputeProfile)
            .filter(ComputeProfile.backend == "ssh_slurm")
            .order_by(ComputeProfile.id)
            .all()
        )
    ]
    db.rollback()
    for profile in detached_profiles:
        try:
            backend = build_compute_backend(profile)
            if isinstance(backend, SSHSlurmComputeBackend):
                backend.cleanup_expired_base_models()
        except Exception:
            logger.exception("Unable to expire remote base models for profile %s", profile.id)
    return cleaned
