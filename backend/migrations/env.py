"""Alembic environment configuration for AL-MedLit.

PostgreSQL is the canonical target. Batch mode (``render_as_batch=True``) is
kept on as cheap insurance: it costs nothing on PostgreSQL and keeps SQLite
compatible for the unit-test fixture in ``tests/conftest.py``.
"""

from logging.config import fileConfig

import sqlalchemy as sa
from alembic import context as alembic_context
from alembic.util import CommandError
from sqlalchemy import create_engine, pool

from al_medlit.core.config import settings
from al_medlit.core.database import Base, register_models

register_models()

RETIRED_REVISION_ALIASES = {
    "d1a4f7c9e2b6": "f8c5d3e0b217",
    "d9a3f5b7c102": "c8d2e4f6a901",
}

config = getattr(alembic_context, "config")
config.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _normalize_retired_revisions(connection: sa.Connection) -> None:
    inspector = sa.inspect(connection)
    if not inspector.has_table("alembic_version"):
        return
    rows = connection.execute(sa.text("SELECT version_num FROM alembic_version")).fetchall()
    for (version_num,) in rows:
        replacement = RETIRED_REVISION_ALIASES.get(version_num)
        if replacement is None:
            continue
        connection.execute(
            sa.text(
                "UPDATE alembic_version SET version_num = :new_rev "
                "WHERE version_num = :old_rev"
            ),
            {"old_rev": version_num, "new_rev": replacement},
        )


def run_migrations_offline() -> None:
    raise CommandError(
        "Offline migration SQL is unsupported because this migration history requires "
        "database inspection and Python data backfills. Run alembic upgrade head "
        "against the target database, or alembic downgrade REVISION for a downgrade."
    )


def run_migrations_online() -> None:
    connectable = create_engine(settings.database_url, poolclass=pool.NullPool)
    with connectable.begin() as norm_connection:
        _normalize_retired_revisions(norm_connection)
    with connectable.connect() as connection:
        getattr(alembic_context, "configure")(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,  # required for SQLite ALTER TABLE
        )
        with getattr(alembic_context, "begin_transaction")():
            getattr(alembic_context, "run_migrations")()


if getattr(alembic_context, "is_offline_mode")():
    run_migrations_offline()
else:
    run_migrations_online()
