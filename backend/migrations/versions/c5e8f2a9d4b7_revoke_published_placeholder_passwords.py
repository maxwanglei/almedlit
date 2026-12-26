"""revoke password hashes of published migration placeholders

f2c9d1e4a6b8, e5f8a1b2c3d4, and b6a7c8d9e0f1 meant to store an unusable
``!``-prefixed sentinel but stored a bcrypt hash of a literal committed to git.
Those accounts looked initialized, so they could not receive activation links
and could be enabled and signed into with the public literal.

Revision ID: c5e8f2a9d4b7
Revises: b8e5f1c3d209
"""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import cache

import sqlalchemy as sa
from alembic import context, op
from passlib.context import CryptContext
from passlib.exc import UnknownHashError

revision: str = "c5e8f2a9d4b7"
down_revision: str | None = "b8e5f1c3d209"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# f2c9d1e4a6b8 wrote its placeholder only to the "admin" row, and usernames are
# immutable, so every other row needs one bcrypt check instead of two.
BOOTSTRAP_ADMIN_USERNAME = "admin"
BOOTSTRAP_ADMIN_PLACEHOLDER = "!" + "x" * 32
BACKFILL_PLACEHOLDER = "!" + "x" * 16

_pwd = CryptContext(schemes=["bcrypt"])


# The backfill migrations reused one hash for every account they created, so
# each distinct hash costs bcrypt rounds only once.
@cache
def _matches_any(password_hash: str, placeholders: tuple[str, ...]) -> bool:
    try:
        return any(_pwd.verify(placeholder, password_hash) for placeholder in placeholders)
    except UnknownHashError:
        return False


def upgrade() -> None:
    if context.is_offline_mode():
        return
    bind = op.get_bind()
    rows = bind.execute(
        sa.text(
            "SELECT id, username, password_hash FROM users WHERE password_hash LIKE :bcrypt_prefix"
        ),
        {"bcrypt_prefix": "$2%"},
    ).all()
    for user_id, username, password_hash in rows:
        placeholders = (
            (BOOTSTRAP_ADMIN_PLACEHOLDER, BACKFILL_PLACEHOLDER)
            if username == BOOTSTRAP_ADMIN_USERNAME
            else (BACKFILL_PLACEHOLDER,)
        )
        if not _matches_any(password_hash, placeholders):
            continue
        now = datetime.now(UTC)
        bind.execute(
            sa.text(
                "UPDATE users SET password_hash = :password_hash, is_active = :is_active, "
                "session_version = session_version + 1, updated_at = :now WHERE id = :id"
            ),
            {
                "id": user_id,
                "password_hash": "!" + secrets.token_urlsafe(32),
                "is_active": False,
                "now": now,
            },
        )
        # Password-reset links issued while the account looked initialized would
        # otherwise come back to life once anything gives it a usable password.
        bind.execute(
            sa.text(
                "UPDATE account_action_tokens SET revoked_at = :now "
                "WHERE user_id = :id AND consumed_at IS NULL AND revoked_at IS NULL"
            ),
            {"id": user_id, "now": now},
        )


def downgrade() -> None:
    # Intentionally do not restore a publicly known credential.
    return
