"""The reclaim queue that keeps failed storage deletes from leaking objects."""

import os
from datetime import UTC, timedelta
from threading import Event

import pytest
from test_artifact_quotas import _package_files, _package_spec, _workspace_projects

from al_medlit.core.models import utc_now
from al_medlit.core.storage import ObjectNotFoundError
from al_medlit.model_artifacts import quota as artifact_quota
from al_medlit.model_artifacts.service import (
    blob_storage_key,
    publish_artifact_package,
    sweep_unregistered_artifact_objects,
    verify_artifact_package,
)
from al_medlit.storage_reclaim.models import OrphanedStorageObject
from al_medlit.storage_reclaim.service import (
    RETRY_BASE_SECONDS,
    reclaim_orphaned_objects,
    record_orphaned_object,
)


def _aware(moment):
    """Normalize a timestamp the SQLite test fixture hands back without a zone."""

    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _queue(db, storage, key: str, *, origin: str = "submission.delete") -> None:
    storage.put_bytes(key, b"{}", content_type="application/json")
    record_orphaned_object(db, key, origin=origin, error=RuntimeError("boom"))


def test_record_orphaned_object_captures_origin_and_backoff(db, object_storage):
    before = utc_now()
    _queue(db, object_storage, "objects/one.json")

    entry = db.query(OrphanedStorageObject).one()
    assert entry.storage_key == "objects/one.json"
    assert entry.origin == "submission.delete"
    assert entry.attempts == 1
    assert entry.last_error == "RuntimeError: boom"
    assert _aware(entry.next_attempt_at) >= before + timedelta(seconds=RETRY_BASE_SECONDS)


def test_recording_the_same_key_twice_keeps_one_row(db, object_storage):
    _queue(db, object_storage, "objects/one.json")
    record_orphaned_object(
        db,
        "objects/one.json",
        origin="submission.create_rollback",
        error=RuntimeError("again"),
    )

    entry = db.query(OrphanedStorageObject).one()
    assert entry.attempts == 2
    assert entry.origin == "submission.create_rollback"


def test_reclaim_deletes_the_object_and_drops_the_row(db, object_storage):
    from al_medlit.core.storage import ObjectNotFoundError

    _queue(db, object_storage, "objects/one.json")
    due = utc_now() + timedelta(seconds=RETRY_BASE_SECONDS + 1)

    result = reclaim_orphaned_objects(db, object_storage, now=due)
    db.commit()

    assert (result.scanned_count, result.reclaimed_count, result.failed_count) == (1, 1, 0)
    assert db.query(OrphanedStorageObject).count() == 0
    try:
        object_storage.get_bytes("objects/one.json")
    except ObjectNotFoundError:
        pass
    else:  # pragma: no cover - only reached on a regression
        raise AssertionError("the reclaimed object is still readable")


def test_reclaim_skips_entries_that_are_not_due_yet(db, object_storage):
    _queue(db, object_storage, "objects/one.json")

    result = reclaim_orphaned_objects(db, object_storage)

    assert result.scanned_count == 0
    assert db.query(OrphanedStorageObject).count() == 1
    assert object_storage.get_bytes("objects/one.json")


def test_reclaim_keeps_and_backs_off_a_key_storage_still_refuses(
    db,
    object_storage,
    monkeypatch,
):
    _queue(db, object_storage, "objects/one.json")
    due = utc_now() + timedelta(seconds=RETRY_BASE_SECONDS + 1)

    def fail_delete(_key):
        raise RuntimeError("storage still down")

    monkeypatch.setattr(object_storage, "delete", fail_delete)
    result = reclaim_orphaned_objects(db, object_storage, now=due)
    db.commit()

    assert (result.reclaimed_count, result.failed_count) == (0, 1)
    entry = db.query(OrphanedStorageObject).one()
    assert entry.attempts == 2
    assert entry.last_error == "RuntimeError: storage still down"
    assert _aware(entry.next_attempt_at) > due
    assert object_storage.get_bytes("objects/one.json")


def test_reclaim_processes_a_bounded_batch(db, object_storage):
    for index in range(3):
        _queue(db, object_storage, f"objects/{index}.json")
    due = utc_now() + timedelta(seconds=RETRY_BASE_SECONDS + 1)

    result = reclaim_orphaned_objects(db, object_storage, limit=2, now=due)
    db.commit()

    assert result.reclaimed_count == 2
    assert db.query(OrphanedStorageObject).count() == 1


def test_reclaim_stops_between_objects_and_leaves_remaining_work_retryable(
    db, object_storage, monkeypatch,
):
    for index in range(3):
        _queue(db, object_storage, f"objects/{index}.json")
    due = utc_now() + timedelta(seconds=RETRY_BASE_SECONDS + 1)
    stop_requested = Event()
    original_delete = object_storage.delete

    def delete_then_stop(key):
        original_delete(key)
        stop_requested.set()

    monkeypatch.setattr(object_storage, "delete", delete_then_stop)
    result = reclaim_orphaned_objects(
        db, object_storage, now=due, should_stop=stop_requested.is_set,
    )
    db.commit()

    assert result.reclaimed_count == 1
    assert result.failed_count == 0
    remaining = db.query(OrphanedStorageObject).order_by(OrphanedStorageObject.id).all()
    assert [entry.storage_key for entry in remaining] == [
        "objects/1.json", "objects/2.json",
    ]
    assert all(entry.attempts == 1 for entry in remaining)
    monkeypatch.setattr(object_storage, "delete", original_delete)
    retried = reclaim_orphaned_objects(db, object_storage, now=due)
    db.commit()
    assert retried.reclaimed_count == 2
    assert db.query(OrphanedStorageObject).count() == 0


class _HookedStorage:
    """Object storage that runs ``before_put(key)`` ahead of every upload."""

    def __init__(self, inner, before_put) -> None:
        self._inner = inner
        self._before_put = before_put

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def put_stream(self, key, *args, **kwargs):
        self._before_put(key)
        return self._inner.put_stream(key, *args, **kwargs)


def _due():
    return utc_now() + timedelta(seconds=RETRY_BASE_SECONDS + 1)


def _project(db):
    *_users, project, _other_project = _workspace_projects(db)
    return project


def _publish(db, storage, project_id):
    return publish_artifact_package(
        db,
        storage,
        project_id=project_id,
        data=_package_spec("Reclaimed package"),
        files=_package_files(),
        actor_user_id=None,
    )


def _fail_publication(db, storage, project_id, *, after_uploads: int) -> list[str]:
    """Fail a publication after some uploads and return the keys it queued."""

    uploads = []

    def fail(key):
        if len(uploads) == after_uploads:
            raise RuntimeError("storage went away")
        uploads.append(key)

    with pytest.raises(RuntimeError, match="storage went away"):
        _publish(db, _HookedStorage(storage, fail), project_id)
    queued = [key for (key,) in db.query(OrphanedStorageObject.storage_key)]
    db.rollback()
    return queued


def _sweep(session_factory, storage) -> int:
    with session_factory() as other:
        result = reclaim_orphaned_objects(other, storage, now=_due())
        other.commit()
        return result.reclaimed_count


def test_reclaim_defers_an_object_rewritten_since_it_was_queued(db, object_storage):
    key = "projects/1/lineage/rewritten.json"
    _queue(db, object_storage, key)
    rewritten = (utc_now() + timedelta(seconds=30)).timestamp()
    os.utime(object_storage.root / key, (rewritten, rewritten))
    due = _due()

    first = reclaim_orphaned_objects(db, object_storage, now=due)
    db.commit()

    assert (first.reclaimed_count, first.failed_count) == (0, 0)
    assert object_storage.get_bytes(key) == b"{}"
    entry = db.query(OrphanedStorageObject).one()
    assert entry.attempts == 1
    assert _aware(entry.next_attempt_at) > due

    # Nobody registered the rewrite either, so it does not leak.
    second = reclaim_orphaned_objects(
        db, object_storage, now=due + timedelta(seconds=RETRY_BASE_SECONDS)
    )
    db.commit()
    assert second.reclaimed_count == 1
    assert db.query(OrphanedStorageObject).count() == 0


def test_retried_publication_takes_its_keys_off_the_reclaim_queue(
    db, object_storage, testing_session_factory
):
    project_id = _project(db).id
    assert _fail_publication(db, object_storage, project_id, after_uploads=1)
    reclaimed = []

    package = _publish(
        db,
        _HookedStorage(
            object_storage,
            lambda _key: reclaimed.append(_sweep(testing_session_factory, object_storage)),
        ),
        project_id,
    )

    assert reclaimed and not any(reclaimed)
    assert db.query(OrphanedStorageObject).count() == 0
    verify_artifact_package(
        db, object_storage, project_id=project_id, package_id=package.id
    )


def test_failed_retry_queues_the_keys_it_claimed_but_never_wrote(db, object_storage):
    project_id = _project(db).id
    queued = _fail_publication(db, object_storage, project_id, after_uploads=1)
    assert len(queued) == 1

    assert _fail_publication(db, object_storage, project_id, after_uploads=0) == queued


def test_publication_survives_a_sweep_of_keys_a_failed_rival_queued(
    db, object_storage, testing_session_factory
):
    project_id = _project(db).id
    uploads = []
    reclaimed = []

    def rival_fails_and_is_swept(key):
        uploads.append(key)
        if len(uploads) != 2:
            return
        with testing_session_factory() as rival:
            assert _fail_publication(
                rival, object_storage, project_id, after_uploads=1
            ) == [uploads[0]]
        reclaimed.append(_sweep(testing_session_factory, object_storage))

    package = _publish(db, _HookedStorage(object_storage, rival_fails_and_is_swept), project_id)

    assert reclaimed == [1]
    assert uploads.count(uploads[0]) == 2
    verify_artifact_package(
        db, object_storage, project_id=project_id, package_id=package.id
    )


def test_unregistered_sweep_rechecks_an_object_rewritten_after_the_listing(
    db, object_storage, monkeypatch
):
    workspace_id = _project(db).workspace_id
    stale, rewritten = (blob_storage_key(workspace_id, digit * 64) for digit in "ab")
    old = (utc_now() - timedelta(days=2)).timestamp()
    for key in (stale, rewritten):
        object_storage.put_bytes(key, b"bytes")
        os.utime(object_storage.root / key, (old, old))
    lock_quota = artifact_quota.lock_workspace_artifact_quota

    def rewrite_before_lock(session, *, workspace_id):
        object_storage.put_bytes(rewritten, b"bytes")
        return lock_quota(session, workspace_id=workspace_id)

    monkeypatch.setattr(artifact_quota, "lock_workspace_artifact_quota", rewrite_before_lock)

    assert sweep_unregistered_artifact_objects(db, object_storage) == 1
    assert object_storage.get_bytes(rewritten) == b"bytes"
    with pytest.raises(ObjectNotFoundError):
        object_storage.get_bytes(stale)
