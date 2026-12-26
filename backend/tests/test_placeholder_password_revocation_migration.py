"""Accounts migrated with public placeholder passwords must stay unusable until activation."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from passlib.context import CryptContext
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from al_medlit.administration import service as admin_service
from al_medlit.auth.models import User
from al_medlit.auth.service import authenticate_user
from al_medlit.core.config import settings
from al_medlit.core.database import register_models
from al_medlit.core.exceptions import ConflictError, NotFoundError
from scripts.bootstrap_admin import bootstrap_admin

PREVIOUS_REVISION = "b8e5f1c3d209"
PRE_BACKFILL_REVISION = "d4e7f0a1b2c3"
NOW = "2026-06-01 00:00:00"
# The literals that f2c9d1e4a6b8, e5f8a1b2c3d4, and b6a7c8d9e0f1 once bcrypt-hashed.
ADMIN_PLACEHOLDER = "!" + "x" * 32
ANNOTATOR_PLACEHOLDER = "!" + "x" * 16
OPS_PASSWORD = "ops-real-password-123"
OPERATOR_ADMIN_PASSWORD = "operator-chosen-password-1"

_pwd = CryptContext(schemes=["bcrypt"])


def _alembic(direction: str, revision: str, database_url: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "alembic", direction, revision],
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ | {"AL_MEDLIT_DATABASE_URL": database_url},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _insert_user(connection, user_id, username, password_hash, *, active, superuser):
    connection.execute(
        text(
            "INSERT INTO users (id, username, password_hash, display_name, is_active, "
            "is_superuser, created_at, updated_at) "
            "VALUES (:id, :username, :password_hash, :username, :active, :superuser, :now, :now)"
        ),
        {
            "id": user_id,
            "username": username,
            "password_hash": password_hash,
            "active": active,
            "superuser": superuser,
            "now": NOW,
        },
    )


def _session_versions(engine) -> dict[str, int]:
    with engine.connect() as connection:
        return dict(connection.execute(text("SELECT username, session_version FROM users")).all())


def _assert_placeholder_accounts_need_activation(engine, accounts: dict[str, str]) -> None:
    register_models()
    session_factory = sessionmaker(bind=engine, autoflush=False)
    with session_factory() as db:
        actor_id = db.query(User).filter(User.username == "ops").one().id
        for username, placeholder in accounts.items():
            user_id = db.query(User).filter(User.username == username).one().id

            assert authenticate_user(db, username, placeholder) is None, username
            db.rollback()

            with pytest.raises(ConflictError, match="Complete account activation"):
                admin_service.set_user_status(
                    db, actor_user_id=actor_id, user_id=user_id, is_active=True
                )
            db.rollback()

            link = admin_service.issue_activation_link(db, actor_user_id=actor_id, user_id=user_id)
            assert link.url, username
            db.rollback()

        assert authenticate_user(db, "ops", OPS_PASSWORD) is not None
        db.rollback()


def test_upgrade_revokes_placeholder_hashes_from_already_applied_migrations(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "bootstrap_admin_username", "admin")
    database_url = f"sqlite:///{tmp_path / 'placeholder-revocation.db'}"
    _alembic("upgrade", PREVIOUS_REVISION, database_url)

    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            _insert_user(
                connection, 101, "admin", _pwd.hash(ADMIN_PLACEHOLDER), active=True, superuser=True
            )
            _insert_user(
                connection, 102, "ops", _pwd.hash(OPS_PASSWORD), active=True, superuser=True
            )
            enabled_hash = _pwd.hash(ANNOTATOR_PLACEHOLDER)
            _insert_user(
                connection, 103, "enabled-annotator", enabled_hash, active=True, superuser=False
            )
            _insert_user(
                connection, 104, "dormant-annotator", enabled_hash, active=False, superuser=False
            )
        # The placeholder hash made the account look initialized, so a reset link
        # could be issued while activation links were refused.
        register_models()
        session_factory = sessionmaker(bind=engine, autoflush=False)
        with session_factory() as db:
            stale_reset = admin_service.issue_password_reset_link(
                db, actor_user_id=102, user_id=101
            )
            db.commit()
        stale_reset_token = stale_reset.url.split("token=", 1)[1]

        _alembic("upgrade", "head", database_url)

        revoked_versions = _session_versions(engine)
        assert revoked_versions["ops"] == 0
        assert revoked_versions["admin"] > 0
        assert revoked_versions["enabled-annotator"] > 0
        with engine.connect() as connection:
            active = dict(connection.execute(text("SELECT username, is_active FROM users")).all())
        assert active == {
            "admin": False,
            "ops": True,
            "enabled-annotator": False,
            "dormant-annotator": False,
        }

        _assert_placeholder_accounts_need_activation(
            engine,
            {
                "admin": ADMIN_PLACEHOLDER,
                "enabled-annotator": ANNOTATOR_PLACEHOLDER,
                "dormant-annotator": ANNOTATOR_PLACEHOLDER,
            },
        )

        _alembic("downgrade", "-1", database_url)
        _alembic("upgrade", "head", database_url)
        assert _session_versions(engine) == revoked_versions

        monkeypatch.setattr(settings, "bootstrap_admin_password", OPERATOR_ADMIN_PASSWORD)
        with session_factory() as db:
            bootstrap_admin(db)
        with session_factory() as db:
            with pytest.raises(NotFoundError):
                admin_service.complete_account_action(
                    db, token=stale_reset_token, password="attacker-chosen-password-1"
                )
            db.rollback()
            assert authenticate_user(db, "admin", OPERATOR_ADMIN_PASSWORD) is not None
    finally:
        engine.dispose()


def test_fresh_install_leaves_backfilled_and_bootstrap_accounts_unusable(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "bootstrap_admin_username", "admin")
    database_url = f"sqlite:///{tmp_path / 'placeholder-fresh-install.db'}"
    _alembic("upgrade", PRE_BACKFILL_REVISION, database_url)

    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            _insert_user(
                connection, 101, "admin", _pwd.hash("change-me-now"), active=True, superuser=True
            )
            _insert_user(
                connection, 102, "ops", _pwd.hash(OPS_PASSWORD), active=True, superuser=True
            )
            workspace_id = connection.execute(
                text("SELECT id FROM workspaces WHERE name = 'Default' AND kind = 'team'")
            ).scalar_one()
            connection.execute(
                text(
                    "INSERT INTO projects (id, name, annotation_schema, settings, workspace_id, "
                    "created_at, updated_at) VALUES (1, 'Legacy', '{}', '{}', :ws, :now, :now)"
                ),
                {"ws": workspace_id, "now": NOW},
            )
            connection.execute(
                text(
                    "INSERT INTO project_tasks (id, project_id, annotation_type, display_name, "
                    "enabled, sort_order, labels, settings, created_at, updated_at) "
                    "VALUES (1, 1, 'ner', 'NER', 1, 0, '[]', '{}', :now, :now)"
                ),
                {"now": NOW},
            )
            connection.execute(
                text(
                    "INSERT INTO documents (id, project_id, text, metadata, created_at, "
                    "updated_at) VALUES (1, 1, 'doc', '{}', :now, :now)"
                ),
                {"now": NOW},
            )
            connection.execute(
                text(
                    "INSERT INTO task_assignments (id, project_id, task_id, document_id, "
                    "annotator_id, status, metadata, created_at, updated_at) "
                    "VALUES (1, 1, 1, 1, 'legacy-annotator', 'assigned', '{}', :now, :now)"
                ),
                {"now": NOW},
            )

        _alembic("upgrade", "head", database_url)

        _assert_placeholder_accounts_need_activation(
            engine,
            {"admin": ADMIN_PLACEHOLDER, "legacy-annotator": ANNOTATOR_PLACEHOLDER},
        )
    finally:
        engine.dispose()
