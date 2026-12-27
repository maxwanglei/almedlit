"""PostgreSQL race between reclaiming an abandoned blob and publishing it again."""

import os
import threading
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from test_artifact_quota_locking_postgres import _quota_workspace, _wait_for_lock_wait
from test_artifact_quotas import _package_files, _package_spec
from test_system_administration_postgres_contention import (
    postgres_session_factory as _shared_postgres_session_factory,
)

from al_medlit.model_artifacts.service import (
    publish_artifact_package,
    verify_artifact_package,
)
from al_medlit.storage_reclaim.models import OrphanedStorageObject
from al_medlit.storage_reclaim.service import reclaim_orphaned_objects, record_orphaned_object

postgres_session_factory = _shared_postgres_session_factory
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        os.getenv("AL_MEDLIT_RUN_POSTGRES_TESTS") != "1",
        reason="Set AL_MEDLIT_RUN_POSTGRES_TESTS=1 to run Docker-backed Postgres tests",
    ),
]


def test_reclaim_waits_for_an_uncommitted_publication_of_the_same_blob(
    postgres_session_factory, object_storage
):
    _manager_id, _workspace_id, project_id = _quota_workspace(postgres_session_factory)
    outcome = {}
    started = threading.Event()

    def reclaim():
        try:
            with postgres_session_factory() as db:
                outcome["pid"] = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
                started.set()
                outcome["result"] = reclaim_orphaned_objects(
                    db, object_storage, now=datetime.now(UTC) + timedelta(hours=1)
                )
                db.commit()
        except Exception as exc:
            outcome["result"] = exc
        finally:
            started.set()

    sweeper = threading.Thread(target=reclaim, daemon=True)
    with postgres_session_factory() as publisher:
        package = publish_artifact_package(
            publisher,
            object_storage,
            project_id=project_id,
            data=_package_spec("Reclaimed package"),
            files=_package_files(),
            actor_user_id=None,
            commit=False,
        )
        package_id = package.id
        keys = {package.manifest_blob.storage_key, *(f.blob.storage_key for f in package.files)}
        # A failed rival publication of the same bytes queued these keys.
        with postgres_session_factory() as rival:
            for key in keys:
                record_orphaned_object(rival, key, origin="model_artifacts.publish_rollback")
        sweeper.start()
        assert started.wait(10), outcome
        _wait_for_lock_wait(postgres_session_factory, outcome["pid"])
        publisher.commit()
    sweeper.join(timeout=15)

    assert not sweeper.is_alive()
    assert outcome["result"].reclaimed_count == 0, outcome
    with postgres_session_factory() as db:
        assert db.query(OrphanedStorageObject).count() == 0
        verify_artifact_package(
            db, object_storage, project_id=project_id, package_id=package_id
        )
