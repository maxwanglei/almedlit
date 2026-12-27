import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOST_KEYS = (
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "AL_MEDLIT_JWT_SECRET",
    "AL_MEDLIT_AUTH_COOKIE_SECURE",
    "AL_MEDLIT_STORAGE_SECRET_KEY",
    "POSTGRES_PORT",
    "AL_MEDLIT_STORAGE_ENDPOINT",
)


def _host_environment(tmp_path, dotenv_text, overrides=None):
    backend = tmp_path / "backend"
    backend.mkdir()
    shutil.copy2(ROOT / "backend/Makefile", backend / "Makefile")
    runner = ROOT / "backend/scripts/run_host.py"
    if runner.exists():
        (backend / "scripts").mkdir()
        (backend / "scripts/__init__.py").touch()
        shutil.copy2(runner, backend / "scripts/run_host.py")
    (tmp_path / ".env").write_text(dotenv_text)
    (backend / "alembic.py").write_text(
        "import json, os\n"
        f"print(json.dumps({{key: os.environ.get(key) for key in {HOST_KEYS!r}}}))\n"
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("AL_MEDLIT_", "POSTGRES_", "MAKE"))
    }
    environment.update(overrides or {})
    result = subprocess.run(
        ["make", "-s", "migrate", f"PYTHON={sys.executable}"],
        cwd=backend,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return json.loads(result.stdout)


def test_host_make_loads_dotenv_credentials_as_literal_values(tmp_path):
    password = "review-password-$dollar-${literal}-`literal`-$(literal)-%value#suffix"
    environment = _host_environment(
        tmp_path,
        "POSTGRES_USER=review_user\n"
        f"POSTGRES_PASSWORD='{password}'\n"
        "AL_MEDLIT_JWT_SECRET=review-jwt-secret-at-least-32-bytes\n"
        "AL_MEDLIT_STORAGE_SECRET_KEY=review-object-storage-secret\n",
    )
    assert environment["POSTGRES_USER"] == "review_user"
    assert environment["POSTGRES_PASSWORD"] == password
    assert environment["AL_MEDLIT_JWT_SECRET"] == "review-jwt-secret-at-least-32-bytes"
    assert environment["AL_MEDLIT_STORAGE_SECRET_KEY"] == "review-object-storage-secret"


def test_host_environment_overrides_dotenv(tmp_path):
    environment = _host_environment(
        tmp_path,
        "POSTGRES_PASSWORD=file-password\nAL_MEDLIT_JWT_SECRET=file-jwt-secret\n",
        {
            "POSTGRES_PASSWORD": "exported-password",
            "AL_MEDLIT_JWT_SECRET": "exported-jwt-secret",
        },
    )
    assert environment["POSTGRES_PASSWORD"] == "exported-password"
    assert environment["AL_MEDLIT_JWT_SECRET"] == "exported-jwt-secret"


@pytest.mark.parametrize("profile,secure", [("laptop", "false"), ("lab", "true")])
def test_host_cookie_default_uses_dotenv_deployment_profile(tmp_path, profile, secure):
    environment = _host_environment(
        tmp_path,
        f"AL_MEDLIT_DEPLOYMENT_PROFILE={profile}\n"
        "AL_MEDLIT_JWT_SECRET=configured-jwt-secret-at-least-32-bytes\n",
    )
    assert environment["AL_MEDLIT_AUTH_COOKIE_SECURE"] == secure


def test_host_laptop_without_config_gets_local_jwt_default(tmp_path):
    environment = _host_environment(tmp_path, "")
    assert environment["AL_MEDLIT_JWT_SECRET"]
    assert len(environment["AL_MEDLIT_JWT_SECRET"].encode()) >= 32
    assert environment["POSTGRES_PORT"] == "5432"
    assert environment["AL_MEDLIT_STORAGE_ENDPOINT"] == "localhost:9000"


def test_host_laptop_treats_blank_dotenv_entries_as_unset(tmp_path):
    environment = _host_environment(
        tmp_path,
        "AL_MEDLIT_JWT_SECRET=\nPOSTGRES_USER=\nAL_MEDLIT_POSTGRES_HOST_PORT=\n",
    )
    assert len(environment["AL_MEDLIT_JWT_SECRET"].encode()) >= 32
    assert environment["POSTGRES_USER"] == "al_medlit"
    assert environment["POSTGRES_PORT"] == "5432"


def test_host_commands_use_the_published_datastore_ports(tmp_path):
    environment = _host_environment(
        tmp_path,
        "AL_MEDLIT_POSTGRES_HOST_PORT=15432\nAL_MEDLIT_MINIO_HOST_PORT=19000\n",
    )
    assert environment["POSTGRES_PORT"] == "15432"
    assert environment["AL_MEDLIT_STORAGE_ENDPOINT"] == "localhost:19000"


def test_explicit_host_endpoints_win_over_published_ports(tmp_path):
    environment = _host_environment(
        tmp_path,
        "AL_MEDLIT_POSTGRES_HOST_PORT=15432\nPOSTGRES_PORT=6432\n"
        "AL_MEDLIT_MINIO_HOST_PORT=19000\nAL_MEDLIT_STORAGE_ENDPOINT=storage.test:9443\n",
    )
    assert environment["POSTGRES_PORT"] == "6432"
    assert environment["AL_MEDLIT_STORAGE_ENDPOINT"] == "storage.test:9443"


@pytest.mark.parametrize(
    "arguments",
    [
        ["upgrade", "head", "--sql"],
        ["upgrade", "9b2d4f6a8c10:a3f6b8c1d2e4", "--sql"],
        ["downgrade", "a3f6b8c1d2e4:9b2d4f6a8c10", "--sql"],
    ],
)
def test_offline_migrations_refuse_incomplete_sql_before_output(arguments):
    result = subprocess.run(
        [sys.executable, "-m", "alembic", *arguments],
        cwd=ROOT / "backend",
        env=os.environ | {
            "AL_MEDLIT_DATABASE_URL": "postgresql+psycopg2://review:review@localhost/review",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode != 0
    assert "Offline migration SQL is unsupported" in result.stderr
    assert "alembic upgrade head" in result.stderr
    assert not any(token in result.stdout for token in ("BEGIN;", "CREATE ", "ALTER "))


@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker Compose CLI unavailable")
def test_backend_waits_for_persistent_attempt_volume_ownership():
    result = subprocess.run(
        [
            "docker", "compose", "--env-file", ".env.example",
            "-f", "infra/docker-compose.yml", "config", "--format", "json",
        ],
        cwd=ROOT,
        env=os.environ | {
            "POSTGRES_PASSWORD": "review-database-password",
            "MINIO_ROOT_PASSWORD": "review-storage-password",
            "AL_MEDLIT_STORAGE_SECRET_KEY": "review-application-storage-password",
            "AL_MEDLIT_JWT_SECRET": "review-jwt-secret-at-least-32-bytes",
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    services = json.loads(result.stdout)["services"]
    prerequisite = services["backend"]["depends_on"].get("runtime-volume-init", {})
    assert prerequisite.get("condition") == "service_completed_successfully"
    initializer = services["runtime-volume-init"]
    assert initializer["volumes"] == [
        {"type": "volume", "source": "attempt_data", "target": "/attempts", "volume": {}},
    ]
