"""Migration round-trip tests for AdminAuditEvent.subject_fingerprint and index."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import DBAPIError

from al_medlit.core.database import Base, register_models

PREVIOUS_REVISION = "f6a1d8c3e902"
CURRENT_REVISION = "a7c4e9b2d105"
NOW = "2026-12-06 12:00:00+00:00"


def _run_alembic(
    direction: str,
    revision: str,
    *,
    database_url: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "alembic", direction, revision],
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ | {"AL_MEDLIT_DATABASE_URL": database_url},
        capture_output=True,
        text=True,
        check=False,
    )


def test_login_audit_fingerprint_migration_round_trip(tmp_path: Path):
    database_path = tmp_path / "login-audit-fingerprint.db"
    database_url = f"sqlite:///{database_path}"
    initial = _run_alembic("upgrade", PREVIOUS_REVISION, database_url=database_url)
    assert initial.returncode == 0, initial.stderr

    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO admin_audit_events "
                    "(id, event_type, details, created_at) "
                    "VALUES (1, 'auth.login_failed', '{\"reason\":\"bad_password\"}', :now)"
                ),
                {"now": NOW},
            )

        upgraded = _run_alembic("upgrade", CURRENT_REVISION, database_url=database_url)
        assert upgraded.returncode == 0, upgraded.stderr

        inspector = inspect(engine)
        columns = {
            column["name"]: column for column in inspector.get_columns("admin_audit_events")
        }
        assert "subject_fingerprint" in columns
        assert columns["subject_fingerprint"]["nullable"] is True
        index_names = {
            index["name"] for index in inspector.get_indexes("admin_audit_events")
        }
        assert {
            "ix_admin_audit_events_subject_fingerprint",
            "ix_admin_audit_events_event_subject_created",
        }.issubset(index_names)

        with engine.begin() as connection:
            preserved = connection.execute(
                text(
                    "SELECT event_type, subject_fingerprint, details "
                    "FROM admin_audit_events WHERE id = 1"
                )
            ).one()
            assert preserved == ("auth.login_failed", None, '{"reason":"bad_password"}')

            connection.execute(
                text(
                    "INSERT INTO admin_audit_events "
                    "(id, event_type, subject_fingerprint, details, created_at) "
                    "VALUES (2, 'auth.login_throttled', '0123456789abcdef', '{}', :now)"
                ),
                {"now": NOW},
            )

            plan = " ".join(
                str(row)
                for row in connection.execute(
                    text(
                        "EXPLAIN QUERY PLAN SELECT COUNT(id) FROM admin_audit_events "
                        "WHERE event_type = 'auth.login_failed' "
                        "AND subject_fingerprint = '0123456789abcdef' "
                        "AND created_at > :now"
                    ),
                    {"now": NOW},
                ).all()
            )
            assert "ix_admin_audit_events_event_subject_created" in plan

        with pytest.raises(DBAPIError, match="append-only"):
            with engine.begin() as connection:
                connection.execute(
                    text(
                        "UPDATE admin_audit_events SET subject_fingerprint = 'tamper' "
                        "WHERE id = 1"
                    )
                )
        with pytest.raises(DBAPIError, match="append-only"):
            with engine.begin() as connection:
                connection.execute(text("DELETE FROM admin_audit_events WHERE id = 1"))

        downgraded = _run_alembic("downgrade", PREVIOUS_REVISION, database_url=database_url)
        assert downgraded.returncode == 0, downgraded.stderr

        inspector = inspect(engine)
        assert "subject_fingerprint" not in {
            column["name"] for column in inspector.get_columns("admin_audit_events")
        }
        downgraded_indexes = {
            index["name"] for index in inspector.get_indexes("admin_audit_events")
        }
        assert "ix_admin_audit_events_subject_fingerprint" not in downgraded_indexes
        assert "ix_admin_audit_events_event_subject_created" not in downgraded_indexes

        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT event_type, details FROM admin_audit_events WHERE id = 1")
            ).one() == ("auth.login_failed", '{"reason":"bad_password"}')
        with pytest.raises(DBAPIError, match="append-only"):
            with engine.begin() as connection:
                connection.execute(text("DELETE FROM admin_audit_events WHERE id = 1"))

        reupgraded = _run_alembic("upgrade", "head", database_url=database_url)
        assert reupgraded.returncode == 0, reupgraded.stderr

        register_models()
        with engine.connect() as connection:
            diffs = compare_metadata(MigrationContext.configure(connection), Base.metadata)
            assert diffs == []
    finally:
        engine.dispose()
