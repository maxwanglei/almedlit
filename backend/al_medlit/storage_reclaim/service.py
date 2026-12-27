"""Retry storage deletes that were abandoned after the database won.

An object delete and the deletion of the row referencing it span two systems
and cannot commit together. Every caller therefore makes the database
authoritative first and treats the storage delete as best effort; without a
follow-up the failed delete silently leaks the object. ``record_orphaned_object``
queues the key instead, and ``reclaim_orphaned_objects`` — driven by the
``al_medlit.storage.reclaim_orphaned_objects`` beat task or the eager API's
periodic maintenance loop — retries until storage confirms the object is gone.

Artifact blob keys are content addressed, so a retried publication writes the
very key its failed predecessor queued. The workspace quota lock arbitrates:
publication registers a blob only while holding it, and reclamation deletes a
workspace object only while holding it. The lock order is quota, then queue row,
then ``ArtifactBlob``.
"""

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from al_medlit.core.database import begin_savepoint
from al_medlit.core.exceptions import NotFoundError
from al_medlit.core.models import utc_now
from al_medlit.core.storage import ObjectStorage, object_last_modified
from al_medlit.storage_reclaim.models import OrphanedStorageObject

logger = logging.getLogger(__name__)

RETRY_BASE_SECONDS = 300
RETRY_MAX_SECONDS = 6 * 60 * 60
# Backlog rows are never dropped; this only escalates the log level so a key
# that storage keeps refusing becomes visible to alerting.
PERSISTENT_FAILURE_ATTEMPTS = 10
MAX_RECORDED_ERROR_CHARS = 2000
_WORKSPACE_KEY_RE = re.compile(r"workspaces/(\d+)/")


@dataclass(frozen=True, slots=True)
class OrphanReclaimResult:
    scanned_count: int
    reclaimed_count: int
    failed_count: int


def _retry_delay(attempts: int) -> timedelta:
    seconds = RETRY_BASE_SECONDS * 2 ** max(attempts - 1, 0)
    return timedelta(seconds=min(seconds, RETRY_MAX_SECONDS))


def _describe(error: BaseException | None) -> str | None:
    if error is None:
        return None
    return f"{type(error).__name__}: {error}"[:MAX_RECORDED_ERROR_CHARS]


def record_orphaned_object(
    db: Session,
    storage_key: str,
    *,
    origin: str,
    error: BaseException | None = None,
    commit: bool = True,
) -> OrphanedStorageObject | None:
    """Queue ``storage_key`` for a later reclaim attempt.

    Callers are already on a failure path that must not be made worse, so this
    logs a queueing failure and leaves the caller's transaction intact. With
    commit=False, errors flushing the caller's own pending changes propagate.
    """

    now = utc_now()
    if not commit:
        db.flush()
    try:
        with begin_savepoint(db):
            entry = (
                db.query(OrphanedStorageObject)
                .filter(OrphanedStorageObject.storage_key == storage_key)
                .with_for_update()
                .one_or_none()
            )
            if entry is None:
                entry = OrphanedStorageObject(storage_key=storage_key, attempts=0)
                db.add(entry)
            entry.origin = origin
            entry.attempts += 1
            entry.last_error = _describe(error)
            entry.last_attempted_at = now
            entry.next_attempt_at = now + _retry_delay(entry.attempts)
            db.flush()
        if commit:
            db.commit()
        return entry
    except Exception:
        logger.exception(
            "Failed to queue an unreferenced object for reclamation",
            extra={"storage_key": storage_key, "origin": origin},
        )
        if commit:
            db.rollback()
        return None


def claim_queued_objects(db: Session, storage_keys: Iterable[str]) -> list[str]:
    """Take keys off the queue for a caller that is about to write them.

    Returns the keys that were queued. Each may still hold the abandoned object,
    so a caller that fails before registering one must queue it again.
    """

    entries = (
        db.query(OrphanedStorageObject)
        .filter(OrphanedStorageObject.storage_key.in_(list(storage_keys)))
        .order_by(OrphanedStorageObject.id)
        .with_for_update()
        .all()
    )
    claimed = [entry.storage_key for entry in entries]
    for entry in entries:
        db.delete(entry)
    db.flush()
    return claimed


def _owning_workspace_id(storage_key: str) -> int | None:
    match = _WORKSPACE_KEY_RE.match(storage_key)
    return int(match[1]) if match else None


def _lock_workspace_publication(db: Session, workspace_id: int) -> None:
    from al_medlit.model_artifacts.quota import lock_workspace_artifact_quota

    try:
        lock_workspace_artifact_quota(db, workspace_id=workspace_id)
    except NotFoundError:
        # Nothing can publish into a workspace that no longer exists.
        logger.debug("Reclaiming objects of deleted workspace %s", workspace_id)


def _rewritten_since_queued(storage: ObjectStorage, entry: OrphanedStorageObject) -> bool:
    if entry.last_attempted_at is None:
        return False
    queued_at = entry.last_attempted_at
    if queued_at.tzinfo is None:
        queued_at = queued_at.replace(tzinfo=UTC)
    modified_at = object_last_modified(storage, entry.storage_key)
    return modified_at is not None and modified_at > queued_at


def reclaim_orphaned_objects(
    db: Session,
    storage: ObjectStorage,
    *,
    limit: int = 200,
    now: datetime | None = None,
    should_stop: Callable[[], bool] | None = None,
    commit_batches: bool = False,
) -> OrphanReclaimResult:
    """Delete queued objects that are due, dropping each row once storage agrees.

    Rows are locked with ``skip_locked`` so concurrent sweeps take disjoint
    batches. A row that fails again keeps its place in the queue with an
    exponentially backed-off next attempt.
    ``should_stop`` leaves unprocessed objects queued during worker shutdown;
    the caller still commits completed work and releases the batch's locks.
    ``commit_batches`` commits after each workspace, so a long sweep blocks
    publication in one workspace at a time.
    """

    moment = now or utc_now()
    bounded_limit = min(max(limit, 1), 10_000)
    due = (
        db.query(OrphanedStorageObject.id, OrphanedStorageObject.storage_key)
        .filter(OrphanedStorageObject.next_attempt_at <= moment)
        .order_by(OrphanedStorageObject.next_attempt_at, OrphanedStorageObject.id)
        .limit(bounded_limit)
        .all()
    )
    entry_ids_by_workspace: dict[int | None, list[int]] = {}
    for entry_id, storage_key in due:
        entry_ids_by_workspace.setdefault(_owning_workspace_id(storage_key), []).append(entry_id)

    scanned = 0
    reclaimed = 0
    failed = 0
    # Quotas are locked in ascending workspace order, like every other path that
    # takes more than one.
    for workspace_id in sorted(entry_ids_by_workspace, key=lambda owner: (owner is None, owner)):
        if should_stop is not None and should_stop():
            break
        if workspace_id is not None:
            _lock_workspace_publication(db, workspace_id)
        entries = (
            db.query(OrphanedStorageObject)
            .filter(
                OrphanedStorageObject.id.in_(entry_ids_by_workspace[workspace_id]),
                OrphanedStorageObject.next_attempt_at <= moment,
            )
            .order_by(OrphanedStorageObject.next_attempt_at, OrphanedStorageObject.id)
            .populate_existing()
            .with_for_update(skip_locked=True)
            .all()
        )
        scanned += len(entries)
        batch_reclaimed, batch_failed = _reclaim_locked_entries(
            db, storage, entries, moment=moment, should_stop=should_stop
        )
        reclaimed += batch_reclaimed
        failed += batch_failed
        if commit_batches:
            db.commit()
    return OrphanReclaimResult(
        scanned_count=scanned,
        reclaimed_count=reclaimed,
        failed_count=failed,
    )


def _reclaim_locked_entries(
    db: Session,
    storage: ObjectStorage,
    entries: Iterable[OrphanedStorageObject],
    *,
    moment: datetime,
    should_stop: Callable[[], bool] | None,
) -> tuple[int, int]:
    reclaimed = 0
    failed = 0
    for entry in entries:
        if should_stop is not None and should_stop():
            break
        if storage_key_is_referenced(
            db, entry.storage_key, include_purged_blobs=False
        ):
            db.delete(entry)
            continue
        try:
            if _rewritten_since_queued(storage, entry):
                # Someone wrote this key again after it was abandoned and may be
                # about to register it. Look again later instead of deleting
                # their bytes.
                entry.last_attempted_at = moment
                entry.next_attempt_at = moment + _retry_delay(entry.attempts)
                continue
            storage.delete(entry.storage_key)
        except Exception as exc:
            failed += 1
            entry.attempts += 1
            entry.last_error = _describe(exc)
            entry.last_attempted_at = moment
            entry.next_attempt_at = moment + _retry_delay(entry.attempts)
            log = logger.error if entry.attempts >= PERSISTENT_FAILURE_ATTEMPTS else logger.warning
            log(
                "Could not reclaim unreferenced object %s after %s attempts: %s",
                entry.storage_key,
                entry.attempts,
                exc,
            )
            continue
        reclaimed += 1
        db.delete(entry)
    db.flush()
    return reclaimed, failed


def storage_key_is_referenced(
    db: Session,
    storage_key: str,
    *,
    include_purged_blobs: bool = True,
    lock_blobs: bool = True,
) -> bool:
    from al_medlit.lineage.models import LineageArtifact
    from al_medlit.model_artifacts.models import ArtifactBlob
    from al_medlit.submission.models import AnnotationSubmission

    if any(
        db.query(model.id).filter(model.storage_key == storage_key).first() is not None
        for model in (AnnotationSubmission, LineageArtifact)
    ):
        return True
    blobs = db.query(ArtifactBlob).filter(ArtifactBlob.storage_key == storage_key)
    if include_purged_blobs:
        return blobs.first() is not None
    from al_medlit.model_artifacts.service import _blob_has_live_package_reference

    blob_query = blobs.order_by(ArtifactBlob.id).populate_existing()
    if lock_blobs:
        blob_query = blob_query.with_for_update()
    return any(
        blob.status != "purged" or _blob_has_live_package_reference(db, blob.id)
        for blob in blob_query
    )
