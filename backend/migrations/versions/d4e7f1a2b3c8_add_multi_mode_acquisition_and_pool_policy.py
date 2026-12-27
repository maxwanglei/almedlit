"""add multi-mode acquisition operating_mode and split_map pool_policy

Revision ID: d4e7f1a2b3c8
Revises: c5e8f2a9d4b7
Create Date: 2026-12-26 23:25:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from al_medlit.core.types import JSONType

revision: str = "d4e7f1a2b3c8"
down_revision: str | None = "c5e8f2a9d4b7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("split_maps") as batch_op:
        batch_op.add_column(
            sa.Column(
                "pool_policy",
                JSONType(),
                nullable=False,
                server_default=sa.text("'{}'"),
            )
        )

    with op.batch_alter_table("learning_cycles") as batch_op:
        batch_op.add_column(
            sa.Column(
                "operating_mode",
                sa.String(length=60),
                nullable=False,
                server_default="rapid_exploration",
            )
        )
        batch_op.create_index(
            batch_op.f("ix_learning_cycles_operating_mode"),
            ["operating_mode"],
            unique=False,
        )

    with op.batch_alter_table("selection_runs") as batch_op:
        batch_op.add_column(
            sa.Column(
                "operating_mode",
                sa.String(length=60),
                nullable=False,
                server_default="rapid_exploration",
            )
        )
        batch_op.create_index(
            batch_op.f("ix_selection_runs_operating_mode"),
            ["operating_mode"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("selection_runs") as batch_op:
        batch_op.drop_index(batch_op.f("ix_selection_runs_operating_mode"))
        batch_op.drop_column("operating_mode")

    with op.batch_alter_table("learning_cycles") as batch_op:
        batch_op.drop_index(batch_op.f("ix_learning_cycles_operating_mode"))
        batch_op.drop_column("operating_mode")

    with op.batch_alter_table("split_maps") as batch_op:
        batch_op.drop_column("pool_policy")
