"""Hash WorkspaceInvite.token into token_hash at rest.

Revision ID: b8e5f1c3d209
Revises: a7c4e9b2d105
"""

import hashlib
from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op

batch_alter_table: Any = op.batch_alter_table

revision: str = "b8e5f1c3d209"
down_revision: str | None = "a7c4e9b2d105"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with batch_alter_table("workspace_invites", schema=None) as batch_op:
        batch_op.add_column(sa.Column("token_hash", sa.String(length=64), nullable=True))

    bind = op.get_bind()
    rows = bind.execute(sa.text("SELECT id, token FROM workspace_invites")).fetchall()
    for invite_id, raw_token in rows:
        token_hash = hashlib.sha256(str(raw_token).encode("utf-8")).hexdigest()
        bind.execute(
            sa.text(
                "UPDATE workspace_invites SET token_hash = :token_hash WHERE id = :invite_id"
            ),
            {"token_hash": token_hash, "invite_id": invite_id},
        )

    with batch_alter_table("workspace_invites", schema=None) as batch_op:
        batch_op.alter_column(
            "token_hash",
            existing_type=sa.String(length=64),
            nullable=False,
        )
        batch_op.create_index(
            batch_op.f("ix_workspace_invites_token_hash"),
            ["token_hash"],
            unique=True,
        )
        batch_op.drop_index(batch_op.f("ix_workspace_invites_token"))
        batch_op.drop_column("token")


def downgrade() -> None:
    with batch_alter_table("workspace_invites", schema=None) as batch_op:
        batch_op.add_column(sa.Column("token", sa.String(length=64), nullable=True))

    bind = op.get_bind()
    bind.execute(sa.text("UPDATE workspace_invites SET token = token_hash"))

    with batch_alter_table("workspace_invites", schema=None) as batch_op:
        batch_op.alter_column(
            "token",
            existing_type=sa.String(length=64),
            nullable=False,
        )
        batch_op.create_index(
            batch_op.f("ix_workspace_invites_token"),
            ["token"],
            unique=True,
        )
        batch_op.drop_index(batch_op.f("ix_workspace_invites_token_hash"))
        batch_op.drop_column("token_hash")
