"""Migration round-trip tests for hashing WorkspaceInvite.token into token_hash."""

import hashlib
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

PREVIOUS_REVISION = "a7c4e9b2d105"
CURRENT_REVISION = "b8e5f1c3d209"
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


def test_workspace_invite_token_hash_migration_round_trip(tmp_path: Path):
    database_path = tmp_path / "workspace-invite-token-hash.db"
    database_url = f"sqlite:///{database_path}"
    initial = _run_alembic("upgrade", PREVIOUS_REVISION, database_url=database_url)
    assert initial.returncode == 0, initial.stderr

    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO users "
                    "(id, username, password_hash, display_name, is_active, is_superuser, "
                    "created_at, updated_at, email) "
                    "VALUES (1, 'invite-admin', 'hash', 'Invite Admin', 1, 0, :now, :now, "
                    "'admin@example.test')"
                ),
                {"now": NOW},
            )
            connection.execute(
                text(
                    "INSERT INTO workspaces "
                    "(id, name, kind, created_by, capability_preset, capability_overrides, "
                    "created_at, updated_at) "
                    "VALUES (10, 'Migration Team', 'team', 1, 'annotate', '[]', :now, :now)"
                ),
                {"now": NOW},
            )
            connection.execute(
                text(
                    "INSERT INTO workspace_invites "
                    "(id, workspace_id, token, role, created_by, created_at, updated_at) "
                    "VALUES (1, 10, 'legacy-raw-token-one', 'annotator', 1, :now, :now)"
                ),
                {"now": NOW},
            )
            connection.execute(
                text(
                    "INSERT INTO workspace_invites "
                    "(id, workspace_id, token, role, created_by, created_at, updated_at) "
                    "VALUES (2, 10, 'legacy-raw-token-two', 'trainer', 1, :now, :now)"
                ),
                {"now": NOW},
            )

        upgraded = _run_alembic("upgrade", CURRENT_REVISION, database_url=database_url)
        assert upgraded.returncode == 0, upgraded.stderr

        inspector = inspect(engine)
        columns = {
            column["name"]: column for column in inspector.get_columns("workspace_invites")
        }
        assert "token_hash" in columns
        assert "token" not in columns
        assert columns["token_hash"]["nullable"] is False

        indexes = {
            index["name"]: index for index in inspector.get_indexes("workspace_invites")
        }
        assert "ix_workspace_invites_token_hash" in indexes
        assert bool(indexes["ix_workspace_invites_token_hash"]["unique"]) is True
        assert "ix_workspace_invites_token" not in indexes

        expected_hash_one = hashlib.sha256(b"legacy-raw-token-one").hexdigest()
        expected_hash_two = hashlib.sha256(b"legacy-raw-token-two").hexdigest()
        with engine.begin() as connection:
            rows = connection.execute(
                text("SELECT id, token_hash FROM workspace_invites ORDER BY id")
            ).fetchall()
            assert rows == [
                (1, expected_hash_one),
                (2, expected_hash_two),
            ]
            assert all(len(token_hash) == 64 for _, token_hash in rows)

            plan = " ".join(
                str(row)
                for row in connection.execute(
                    text(
                        "EXPLAIN QUERY PLAN SELECT id FROM workspace_invites "
                        "WHERE token_hash = :token_hash"
                    ),
                    {"token_hash": expected_hash_one},
                ).all()
            )
            assert "ix_workspace_invites_token_hash" in plan

        with pytest.raises(DBAPIError):
            with engine.begin() as connection:
                connection.execute(
                    text(
                        "INSERT INTO workspace_invites "
                        "(id, workspace_id, token_hash, role, created_by, created_at, updated_at) "
                        "VALUES (3, 10, :token_hash, 'annotator', 1, :now, :now)"
                    ),
                    {"token_hash": expected_hash_one, "now": NOW},
                )

        downgraded = _run_alembic("downgrade", PREVIOUS_REVISION, database_url=database_url)
        assert downgraded.returncode == 0, downgraded.stderr

        inspector = inspect(engine)
        downgraded_columns = {
            column["name"]: column for column in inspector.get_columns("workspace_invites")
        }
        assert "token" in downgraded_columns
        assert "token_hash" not in downgraded_columns
        assert downgraded_columns["token"]["nullable"] is False

        downgraded_indexes = {
            index["name"]: index for index in inspector.get_indexes("workspace_invites")
        }
        assert "ix_workspace_invites_token" in downgraded_indexes
        assert bool(downgraded_indexes["ix_workspace_invites_token"]["unique"]) is True
        assert "ix_workspace_invites_token_hash" not in downgraded_indexes

        with engine.connect() as connection:
            downgraded_rows = connection.execute(
                text("SELECT id, role, token FROM workspace_invites ORDER BY id")
            ).fetchall()
            assert len(downgraded_rows) == 2
            assert downgraded_rows[0][:2] == (1, "annotator")
            assert downgraded_rows[1][:2] == (2, "trainer")
            assert len({row[2] for row in downgraded_rows}) == 2

        reupgraded = _run_alembic("upgrade", "head", database_url=database_url)
        assert reupgraded.returncode == 0, reupgraded.stderr

        inspector = inspect(engine)
        reupgraded_columns = {
            column["name"] for column in inspector.get_columns("workspace_invites")
        }
        assert "token_hash" in reupgraded_columns
        assert "token" not in reupgraded_columns

        register_models()
        with engine.connect() as connection:
            diffs = compare_metadata(MigrationContext.configure(connection), Base.metadata)
            assert diffs == []
    finally:
        engine.dispose()
