from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, SessionTransaction, sessionmaker

from al_medlit.core.config import settings


class Base(DeclarativeBase):
    pass


engine = create_engine(settings.database_url, echo=settings.echo_sql, pool_pre_ping=True)

if engine.dialect.name == "sqlite":
    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(connection, _record) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def begin_savepoint(db: Session) -> SessionTransaction:
    """Create a savepoint that participates in the caller's outer transaction."""
    connection = db.connection()
    if (
        connection.dialect.name == "sqlite"
        and not connection.connection.driver_connection.in_transaction
    ):
        connection.exec_driver_sql("BEGIN")
    return db.begin_nested()


def register_models() -> None:
    """Import model modules so SQLAlchemy metadata is fully registered."""

    from al_medlit.administration import models as _administration_models  # noqa: F401
    from al_medlit.annotation import models as _annotation_models  # noqa: F401
    from al_medlit.auth import models as _auth_models  # noqa: F401
    from al_medlit.co_learning.error_guideline_learning import models as _egl_models  # noqa: F401
    from al_medlit.corpus import models as _corpus_models  # noqa: F401
    from al_medlit.evidence import models as _evidence_models  # noqa: F401
    from al_medlit.guideline import models as _guideline_models  # noqa: F401
    from al_medlit.inference import models as _inference_models  # noqa: F401
    from al_medlit.lineage import models as _lineage_models  # noqa: F401
    from al_medlit.model_artifacts import models as _model_artifact_models  # noqa: F401
    from al_medlit.project import models as _project_models  # noqa: F401
    from al_medlit.storage_reclaim import models as _storage_reclaim_models  # noqa: F401
    from al_medlit.submission import models as _submission_models  # noqa: F401
    from al_medlit.training import models as _training_models  # noqa: F401
    from al_medlit.workflow import models as _workflow_models  # noqa: F401
    from al_medlit.workspace import models as _workspace_models  # noqa: F401


def init_db(bind: Engine | None = None) -> None:
    """Create all tables for explicit local bootstrap and tests.

    Application startup should not call this directly. Runtime schema management
    belongs to Alembic migrations; this helper remains for explicit setup paths
    such as tests and local seeding.
    """

    register_models()
    Base.metadata.create_all(bind=bind or engine)


def _resolve_alembic_backend_root() -> Path:
    candidates: list[Path] = []
    module_path = Path(__file__).resolve()
    if len(module_path.parents) >= 3:
        candidates.append(module_path.parents[2])
    cwd = Path.cwd().resolve()
    candidates.append(cwd)
    candidates.append(cwd / "backend")

    seen: set[Path] = set()
    checked: list[str] = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        checked.append(str(candidate))
        if (candidate / "alembic.ini").is_file() and (candidate / "migrations").is_dir():
            return candidate

    searched = ", ".join(checked)
    raise RuntimeError(
        "Unable to locate Alembic configuration (`alembic.ini` and `migrations/`) "
        f"while verifying database schema readiness. Searched: {searched}"
    )


def ensure_schema_ready(bind: Engine | None = None) -> None:
    """Verify that the configured database already has the expected schema.

    Runtime startup should not create tables implicitly. Explicit setup paths,
    such as seeding, can use this guard to fail fast with a clear migration
    instruction instead of triggering lower-level database errors later.
    """

    inspection_engine = bind or engine
    register_models()

    existing_tables = set(inspect(inspection_engine).get_table_names())
    expected_tables = set(Base.metadata.tables)
    missing_tables = sorted(expected_tables - existing_tables)

    if missing_tables:
        missing = ", ".join(missing_tables)
        raise RuntimeError(
            "Database schema is not initialized. Run `alembic upgrade head` "
            f"before continuing. Missing tables: {missing}"
        )

    if "alembic_version" not in existing_tables:
        raise RuntimeError(
            "Database schema is missing Alembic version metadata. Run "
            "`alembic upgrade head` before continuing."
        )

    with inspection_engine.connect() as connection:
        current_revisions = {
            row[0]
            for row in connection.execute(text("SELECT version_num FROM alembic_version"))
            if row[0]
        }

    from alembic.config import Config
    from alembic.script import ScriptDirectory

    backend_root = _resolve_alembic_backend_root()
    alembic_config = Config(str(backend_root / "alembic.ini"))
    alembic_config.set_main_option("script_location", str(backend_root / "migrations"))
    expected_heads = set(ScriptDirectory.from_config(alembic_config).get_heads())
    if current_revisions != expected_heads:
        current_desc = ", ".join(sorted(current_revisions)) or "<none>"
        expected_desc = ", ".join(sorted(expected_heads)) or "<none>"
        raise RuntimeError(
            "Database schema is out of date "
            f"(current Alembic revision: {current_desc}; expected head: {expected_desc}). "
            "Run `alembic upgrade head` before continuing."
        )
