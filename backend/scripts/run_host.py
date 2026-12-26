from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NoReturn

from dotenv import dotenv_values


def main() -> NoReturn:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m scripts.run_host MODULE [ARG ...]")

    root = Path(__file__).resolve().parents[2]
    # Compose reads a blank ``KEY=`` line as unset, and .env.example ships
    # several, so blank entries must not block the defaults below.
    environment = {
        key: value
        for key, value in dotenv_values(root / ".env", interpolate=False).items()
        if value
    } | dict(os.environ)
    postgres_port = environment.get("AL_MEDLIT_POSTGRES_HOST_PORT") or "5432"
    minio_port = environment.get("AL_MEDLIT_MINIO_HOST_PORT") or "9000"
    defaults = {
        "POSTGRES_USER": "al_medlit",
        "POSTGRES_PASSWORD": "al_medlit",
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": postgres_port,
        "POSTGRES_DB": "al_medlit",
        "AL_MEDLIT_STORAGE_SECURE": "true",
        "AL_MEDLIT_STORAGE_ENDPOINT": f"localhost:{minio_port}",
        "AL_MEDLIT_STORAGE_BUCKET": "al-medlit",
        "AL_MEDLIT_STORAGE_ACCESS_KEY": "al-medlit-app",
        "AL_MEDLIT_STORAGE_SECRET_KEY": "",
        "AL_MEDLIT_DEPLOYMENT_PROFILE": "laptop",
        "AL_MEDLIT_STORAGE_CA_CERT_PATH": str(root / "infra/certs/minio/CAs/ca.crt"),
    }
    for key, value in defaults.items():
        environment.setdefault(key, value)
    is_laptop = environment["AL_MEDLIT_DEPLOYMENT_PROFILE"].strip().lower() == "laptop"
    environment.setdefault("AL_MEDLIT_AUTH_COOKIE_SECURE", "false" if is_laptop else "true")
    if is_laptop:
        environment.setdefault(
            "AL_MEDLIT_JWT_SECRET", "local-dev-jwt-secret-not-for-production-0123456789",
        )

    os.execve(sys.executable, [sys.executable, "-m", *sys.argv[1:]], environment)


if __name__ == "__main__":
    main()
