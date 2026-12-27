"""record selection eligible pool and placeholder feedback outputs

Revision ID: a7c3e9f1b2d4
Revises: e8f2a4b6c1d9
Create Date: 2026-12-27 09:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from al_medlit.core.types import JSONType

revision: str = "a7c3e9f1b2d4"
down_revision: str | None = "e8f2a4b6c1d9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("selection_set_versions") as batch_op:
        batch_op.add_column(sa.Column("eligible_item_ids", JSONType(), nullable=True))
    with op.batch_alter_table("feedback_candidates") as batch_op:
        batch_op.add_column(
            sa.Column(
                "output_is_placeholder",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("false"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("feedback_candidates") as batch_op:
        batch_op.drop_column("output_is_placeholder")
    with op.batch_alter_table("selection_set_versions") as batch_op:
        batch_op.drop_column("eligible_item_ids")
