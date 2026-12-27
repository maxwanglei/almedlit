"""Verify an optional runtime before starting its dedicated Celery queue."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from al_medlit.training.runtime_profiles import RUNTIME_PROFILES
from scripts.runtime_preflight import (
    collect_runtime_readiness,
    compute_profile_fragment,
    normalize_worker_image_digest,
)
from scripts.start_api import _run_security_checks


def _resolve_existing_ancestor(path: Path) -> Path:
    candidate = Path(os.path.abspath(str(path)))
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    return candidate


def _resolve_scratch_root() -> str:
    for env_key in ("TMPDIR", "TEMP", "TMP"):
        value = os.environ.get(env_key)
        if value and value.strip():
            return value.strip()
    return tempfile.gettempdir()


def _free_bytes_for_path(path: Path) -> int:
    try:
        return shutil.disk_usage(_resolve_existing_ancestor(path)).free
    except OSError:
        return 0


def main() -> None:
    profile_key = os.environ.get("AL_MEDLIT_RUNTIME_PROFILE", "")
    if profile_key not in RUNTIME_PROFILES:
        raise SystemExit("AL_MEDLIT_RUNTIME_PROFILE must name a supported worker runtime")
    descriptor = RUNTIME_PROFILES[profile_key]
    queue = os.environ.get("AL_MEDLIT_WORKER_QUEUE", descriptor.queue)
    if queue != descriptor.queue:
        raise SystemExit(
            f"Worker queue {queue!r} does not match runtime profile {profile_key!r}"
        )

    try:
        concurrency = int(os.environ.get("AL_MEDLIT_WORKER_CONCURRENCY", "1"))
    except ValueError as exc:
        raise SystemExit("Worker concurrency must be a positive integer") from exc
    if concurrency < 1:
        raise SystemExit("Worker concurrency must be a positive integer")
    if descriptor.required_device != "cpu" and concurrency != 1:
        raise SystemExit("Accelerator worker concurrency must be 1 per device")

    _run_security_checks()

    image_digest = normalize_worker_image_digest(
        os.environ.get("AL_MEDLIT_WORKER_IMAGE_DIGEST")
    )
    scratch_root = _resolve_scratch_root()
    report = collect_runtime_readiness(
        profile_key,
        scratch_root=scratch_root,
        worker_image_digest=image_digest,
    )
    if hasattr(report, "scratch_available_bytes"):
        attempt_root = os.environ.get("AL_MEDLIT_LOCAL_ATTEMPT_ROOT")
        if attempt_root:
            attempt_free = _free_bytes_for_path(Path(attempt_root))
            if attempt_free < descriptor.minimum_scratch_bytes:
                effective_free = min(report.scratch_available_bytes, attempt_free)
                report = report.model_copy(
                    update={
                        "scratch_available_bytes": effective_free,
                        "ready": False,
                    }
                )
    report_path = Path(
        os.environ.get(
            "AL_MEDLIT_RUNTIME_REPORT_PATH",
            "/var/lib/al-medlit/runtime-report.json",
        )
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(compute_profile_fragment(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, report_path)
    if not report.ready:
        missing = ", ".join(report.missing_dependencies) or "none"
        image_attestation = "present" if report.worker_image_digest else "missing"
        scratch_bytes = getattr(report, "scratch_available_bytes", None)
        scratch_path = getattr(report, "scratch_path", scratch_root)
        raise SystemExit(
            f"Runtime {profile_key} is not ready "
            f"(missing dependencies: {missing}; device: {report.device}; "
            f"storage: {report.storage_access_verified}; "
            f"scratch: {scratch_bytes} bytes at {scratch_path}; "
            f"image digest: {image_attestation})"
        )

    os.execvp(
        "celery",
        (
            "celery",
            "-A",
            "al_medlit.celery_app:app",
            "worker",
            "--loglevel=info",
            f"--queues={queue}",
            "--pool=prefork",
            f"--concurrency={concurrency}",
            "--prefetch-multiplier=1",
        ),
    )


if __name__ == "__main__":
    main()
