"""Validate the deployment, then start a control-plane Celery process."""

from __future__ import annotations

import os
import sys
from typing import NoReturn

from scripts.start_api import _run_security_checks


def main() -> NoReturn:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m scripts.start_celery COMMAND [ARG ...]")

    _run_security_checks()

    os.execvp("celery", ["celery", "-A", "al_medlit.celery_app:app", *sys.argv[1:]])


if __name__ == "__main__":
    main()
