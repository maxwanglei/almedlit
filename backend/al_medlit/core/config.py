import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine.url import URL, make_url

DEFAULT_JWT_SECRET = "change-me-in-production-change-me"
PUBLISHED_DEV_JWT_SECRET = "local-dev-jwt-secret-not-for-production-0123456789"
_WEAK_JWT_SECRET_MARKERS = ("not-for-production", "change-me", "changeme")
DEFAULT_BOOTSTRAP_ADMIN_PASSWORD = "change-me-now"
FORBIDDEN_BOOTSTRAP_ADMIN_PASSWORDS = frozenset(
    {
        DEFAULT_BOOTSTRAP_ADMIN_PASSWORD,
        # Early migrations bcrypt-hashed these placeholders into users.password_hash,
        # and they are committed to git.
        "!" + "x" * 32,
        "!" + "x" * 16,
    }
)

# Placeholder and vendor-default credentials that must never reach a deployed
# datastore. These are the values shipped in .env.example and the local
# development defaults below, all of which are public knowledge.
FORBIDDEN_DEPLOYMENT_SECRETS = frozenset(
    {
        "",
        "change-me",
        "changeme",
        "al_medlit",
        "password",
        "postgres",
        "minioadmin",
    }
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AL_MEDLIT_")

    app_name: str = "AL-MedLit"

    # Single canonical stack: PostgreSQL + Redis + MinIO. The deployment
    # profile (laptop vs lab) varies topology, not storage technology.
    database_url: str = "postgresql+psycopg2://al_medlit:al_medlit@localhost:5432/al_medlit"
    echo_sql: bool = False

    # Default to the laptop profile: tasks execute eagerly unless the lab
    # profile overrides these values to point at Redis.
    celery_broker_url: str = "memory://"
    celery_task_always_eager: bool = True
    training_max_runtime_seconds: int = Field(default=86400, ge=60)
    training_max_queue_wait_seconds: int = Field(default=604800, ge=60)
    training_supervisor_poll_seconds: float = Field(default=5.0, ge=0.1, le=30)
    training_termination_grace_seconds: float = Field(default=10.0, ge=0.1, le=60)
    # Deployment profile for capability infra-filtering: "laptop" | "lab".
    # The lab Docker Compose profile sets AL_MEDLIT_DEPLOYMENT_PROFILE=lab.
    deployment_profile: str = "laptop"
    # Shared durable root for local attempt bundles, process identity, logs,
    # metrics, and recovery state. Compose mounts this path into every Python
    # service that can submit or reconcile work.
    local_attempt_root: str = str(Path(tempfile.gettempdir()) / "al-medlit-attempts")
    # Root directory holding operator-provisioned SSH known_hosts and identity
    # files for ssh_slurm compute profiles.
    ssh_config_root: str = ""

    # Auth / JWT. jwt_secret MUST be overridden in production via
    # AL_MEDLIT_JWT_SECRET. Public registration requires explicit opt-in.
    jwt_secret: str = DEFAULT_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    allow_self_registration: bool = False
    default_workspace_artifact_quota_bytes: int = Field(default=10 * 1024**3, ge=0)
    auth_cookie_secure: bool = True

    # Failed-credential response threshold for existing and unknown names.
    # Password verification still occurs so the owner can always authenticate.
    # The nginx source-address limiter bounds attempt rate. Set 0 to disable.
    login_failure_threshold: int = 10
    login_failure_window_minutes: int = 15

    # Optional one-time bootstrap superuser credentials for the explicit
    # scripts.bootstrap_admin command. Migrations must not create loginable
    # accounts from these settings.
    bootstrap_admin_username: str = "admin"
    bootstrap_admin_password: str = ""

    storage_endpoint: str = "localhost:9000"
    storage_access_key: str = "al_medlit"
    storage_secret_key: str = "al_medlit"
    storage_bucket: str = "al-medlit"
    storage_secure: bool = True
    # Optional private CA used to verify an internal MinIO TLS certificate.
    # Leave blank for endpoints whose certificates chain to the system roots.
    storage_ca_cert_path: str = ""
    # Object storage backend: "minio" (canonical) or "local" (tests/dev).
    storage_backend: Literal["minio", "local"] = "minio"
    storage_local_dir: str = "./object_store"
    # MinIO is S3-compatible. These modes are applied to every object upload;
    # the key identifier is not secret and is required only for SSE-KMS.
    storage_encryption_mode: Literal["none", "sse-s3", "sse-kms"] = "none"
    storage_kms_key_id: str = ""

    # Default thresholds for error-guideline learning.
    error_pattern_min_examples: int = 3
    confident_disagreement_threshold: float = 0.85

    # NCBI credentials are optional. Importer requests share a conservative
    # process-local limit of 3 req/s, including the PMC ID Converter.
    ncbi_api_key: str = ""
    ncbi_email: str = ""
    ncbi_tool: str = "al-medlit"
    ncbi_eutils_base: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    ncbi_idconv_base: str = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
    ncbi_request_timeout: float = 30.0

    @model_validator(mode="after")
    def _apply_postgres_env_database_url(self) -> "Settings":
        explicit_url = os.environ.get("AL_MEDLIT_DATABASE_URL", "").strip()
        if explicit_url:
            return self
        if "database_url" in self.model_fields_set and self.database_url.strip():
            return self
        postgres_keys = (
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_DB",
        )
        if any(key in os.environ for key in postgres_keys):
            port_raw = os.environ.get("POSTGRES_PORT", "5432").strip() or "5432"
            self.database_url = URL.create(
                "postgresql+psycopg2",
                username=os.environ.get("POSTGRES_USER", "al_medlit") or "al_medlit",
                password=os.environ.get("POSTGRES_PASSWORD", ""),
                host=os.environ.get("POSTGRES_HOST", "localhost") or "localhost",
                port=int(port_raw),
                database=os.environ.get("POSTGRES_DB", "al_medlit") or "al_medlit",
            ).render_as_string(hide_password=False)
        return self

    def validate_jwt_secret(self) -> None:
        if not self.jwt_secret.strip() or self.jwt_secret == DEFAULT_JWT_SECRET:
            raise RuntimeError(
                "AL_MEDLIT_JWT_SECRET must be set to a non-default value before "
                "starting the API"
            )
        if len(self.jwt_secret.encode("utf-8")) < 32:
            raise RuntimeError("AL_MEDLIT_JWT_SECRET must be at least 32 UTF-8 bytes")
        if self.deployment_profile.strip().lower() != "laptop":
            normalized = self.jwt_secret.strip().lower()
            if (
                self.jwt_secret.strip() == PUBLISHED_DEV_JWT_SECRET
                or normalized in FORBIDDEN_DEPLOYMENT_SECRETS
                or any(marker in normalized for marker in _WEAK_JWT_SECRET_MARKERS)
            ):
                raise RuntimeError(
                    "AL_MEDLIT_JWT_SECRET must not use a published development or "
                    "placeholder value outside the laptop deployment profile; "
                    "generate one with: openssl rand -hex 32"
                )
            if len(set(self.jwt_secret)) < 8:
                raise RuntimeError(
                    "AL_MEDLIT_JWT_SECRET must contain at least 8 distinct characters "
                    "outside the laptop deployment profile; generate one with: "
                    "openssl rand -hex 32"
                )

    def validate_runtime_secrets(self) -> None:
        self.validate_jwt_secret()
        self.validate_bootstrap_admin_password()
        self.validate_auth_cookie()
        self.validate_storage_transport()

    def validate_auth_cookie(self) -> None:
        if not self.auth_cookie_secure and self.deployment_profile.strip().lower() != "laptop":
            raise RuntimeError(
                "AL_MEDLIT_AUTH_COOKIE_SECURE must be true outside the laptop "
                "deployment profile"
            )

    def validate_storage_transport(self) -> None:
        if self.storage_backend == "minio" and not self.storage_secure:
            raise RuntimeError(
                "AL_MEDLIT_STORAGE_SECURE must be true for the MinIO backend; "
                "unencrypted object-storage transport is not supported"
            )

    def validate_bootstrap_admin_password(self, *, require_configured: bool = False) -> None:
        password = self.bootstrap_admin_password
        if not password.strip():
            if require_configured:
                raise RuntimeError(
                    "AL_MEDLIT_BOOTSTRAP_ADMIN_PASSWORD must be set before creating "
                    "the bootstrap admin"
                )
            return
        if password.strip() in FORBIDDEN_BOOTSTRAP_ADMIN_PASSWORDS:
            raise RuntimeError(
                "AL_MEDLIT_BOOTSTRAP_ADMIN_PASSWORD must not use a known default value"
            )
        password_bytes = len(password.encode("utf-8"))
        if password_bytes < 12:
            raise RuntimeError(
                "AL_MEDLIT_BOOTSTRAP_ADMIN_PASSWORD must be at least 12 UTF-8 bytes"
            )
        if password_bytes > 72:
            raise RuntimeError(
                "AL_MEDLIT_BOOTSTRAP_ADMIN_PASSWORD must be at most 72 UTF-8 bytes"
            )

    def validate_deployment_secrets(self) -> None:
        """Reject known placeholder credentials for networked datastores.

        Called from the container entrypoint rather than the FastAPI lifespan:
        the local development defaults (SQLite, local object storage) are
        legitimately weak, and only a networked deployment needs this gate.
        """

        self.validate_storage_transport()
        if self.deployment_profile.strip().lower() != "laptop":
            self.validate_jwt_secret()

        if self.storage_backend == "minio":
            root_password = os.environ.get("MINIO_ROOT_PASSWORD")
            if root_password is not None:
                if root_password.strip().lower() in FORBIDDEN_DEPLOYMENT_SECRETS:
                    raise RuntimeError("MINIO_ROOT_PASSWORD must not use a placeholder value")
                _validate_deployment_password(root_password, "MINIO_ROOT_PASSWORD")
            secret = self.storage_secret_key.strip()
            if secret.lower() in FORBIDDEN_DEPLOYMENT_SECRETS:
                raise RuntimeError(
                    "AL_MEDLIT_STORAGE_SECRET_KEY (MINIO_ROOT_PASSWORD) is a known "
                    "placeholder value. Set a strong unique secret before starting "
                    "the API; generate one with: openssl rand -hex 32"
                )
            _validate_deployment_password(secret, "AL_MEDLIT_STORAGE_SECRET_KEY")

        url = make_url(self.database_url)
        # A URL without a host is a local file database (SQLite) and carries no
        # password to validate.
        if url.host:
            db_password = (url.password or "").strip()
            if db_password.lower() in FORBIDDEN_DEPLOYMENT_SECRETS:
                raise RuntimeError(
                    "The database password in AL_MEDLIT_DATABASE_URL "
                    "(POSTGRES_PASSWORD) is a known placeholder value. Set a "
                    "strong unique password before starting the API; generate one "
                    "with: openssl rand -hex 32"
                )
            _validate_deployment_password(db_password, "AL_MEDLIT_DATABASE_URL")


def _validate_deployment_password(secret: str, setting_name: str) -> None:
    if len(secret.encode("utf-8")) < 16 or len(set(secret)) < 8:
        raise RuntimeError(
            f"{setting_name} must contain at least 16 UTF-8 bytes and 8 distinct "
            "characters. Generate a unique secret with: openssl rand -hex 32"
        )


settings = Settings()
