"""add egl stage roles and round decision telemetry

Revision ID: e8f2a4b6c1d9
Revises: d4e7f1a2b3c8
Create Date: 2026-12-27 02:15:00.000000
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import context, op

from al_medlit.core.types import JSONType

revision: str = "e8f2a4b6c1d9"
down_revision: str | None = "d4e7f1a2b3c8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_UNLABELED_INDEX = "uq_error_patterns_active_unlabeled"
OLD_LABELED_INDEX = "uq_error_patterns_active_labeled"

NEW_ACTIVE_INDEX_SPECS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("000", (), "label_type IS NULL AND causal_stage IS NULL AND field_role IS NULL"),
    (
        "100",
        ("label_type",),
        "label_type IS NOT NULL AND causal_stage IS NULL AND field_role IS NULL",
    ),
    (
        "010",
        ("causal_stage",),
        "label_type IS NULL AND causal_stage IS NOT NULL AND field_role IS NULL",
    ),
    (
        "110",
        ("label_type", "causal_stage"),
        "label_type IS NOT NULL AND causal_stage IS NOT NULL AND field_role IS NULL",
    ),
    (
        "001",
        ("field_role",),
        "label_type IS NULL AND causal_stage IS NULL AND field_role IS NOT NULL",
    ),
    (
        "101",
        ("label_type", "field_role"),
        "label_type IS NOT NULL AND causal_stage IS NULL AND field_role IS NOT NULL",
    ),
    (
        "011",
        ("causal_stage", "field_role"),
        "label_type IS NULL AND causal_stage IS NOT NULL AND field_role IS NOT NULL",
    ),
    (
        "111",
        ("label_type", "causal_stage", "field_role"),
        "label_type IS NOT NULL AND causal_stage IS NOT NULL AND field_role IS NOT NULL",
    ),
)


def _merge_stage_duplicates_before_downgrade() -> None:
    if context.is_offline_mode():
        return
    connection = op.get_bind()
    metadata = sa.MetaData()
    patterns = sa.Table("error_patterns", metadata, autoload_with=connection)
    guideline_atoms = sa.Table("guideline_atoms", metadata, autoload_with=connection)
    training_actions = sa.Table("training_actions", metadata, autoload_with=connection)

    rows = connection.execute(
        sa.select(
            patterns.c.id,
            patterns.c.project_id,
            patterns.c.task_type,
            patterns.c.error_type,
            patterns.c.label_type,
            patterns.c.example_count,
            patterns.c.example_ids,
        )
        .where(patterns.c.status == "active")
        .order_by(patterns.c.id)
    ).mappings()

    grouped: dict[tuple[int, str, str, str | None], list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            row["project_id"],
            row["task_type"],
            row["error_type"],
            row["label_type"],
        )
        grouped[key].append(dict(row))

    for duplicates in grouped.values():
        if len(duplicates) < 2:
            continue
        keeper = duplicates[0]
        merged_examples: list = []
        merged_count = 0
        for pattern in duplicates:
            merged_count += int(pattern["example_count"] or 0)
            examples = pattern["example_ids"] or []
            if isinstance(examples, list):
                merged_examples.extend(examples)

        connection.execute(
            patterns.update()
            .where(patterns.c.id == keeper["id"])
            .values(example_count=merged_count, example_ids=merged_examples)
        )
        for duplicate in duplicates[1:]:
            dup_id = duplicate["id"]
            connection.execute(
                guideline_atoms.update()
                .where(guideline_atoms.c.error_pattern_id == dup_id)
                .values(error_pattern_id=keeper["id"])
            )
            connection.execute(
                training_actions.update()
                .where(training_actions.c.error_pattern_id == dup_id)
                .values(error_pattern_id=keeper["id"])
            )
            connection.execute(patterns.delete().where(patterns.c.id == dup_id))


def upgrade() -> None:
    with op.batch_alter_table("error_patterns") as batch_op:
        batch_op.drop_index(OLD_LABELED_INDEX)
        batch_op.drop_index(OLD_UNLABELED_INDEX)
        batch_op.add_column(sa.Column("causal_stage", sa.String(length=120), nullable=True))
        batch_op.add_column(sa.Column("field_role", sa.String(length=60), nullable=True))
        batch_op.add_column(
            sa.Column(
                "attribution_method",
                sa.String(length=60),
                nullable=False,
                server_default="rule_diff",
            )
        )
        batch_op.add_column(
            sa.Column(
                "repeat_count_after_repair",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        for suffix, extra_cols, clause in NEW_ACTIVE_INDEX_SPECS:
            batch_op.create_index(
                f"uq_error_patterns_active_{suffix}",
                ["project_id", "task_type", "error_type", *extra_cols],
                unique=True,
                postgresql_where=sa.text(f"status = 'active' AND {clause}"),
                sqlite_where=sa.text(f"status = 'active' AND {clause}"),
            )

    with op.batch_alter_table("round_annotation_decisions") as batch_op:
        batch_op.add_column(
            sa.Column(
                "review_origin",
                sa.String(length=40),
                nullable=False,
                server_default="protocol_sampled",
            )
        )
        batch_op.add_column(sa.Column("active_review_seconds", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("evidence_marking_seconds", sa.Float(), nullable=True))
        batch_op.add_column(
            sa.Column(
                "error_tags",
                JSONType(),
                nullable=False,
                server_default=sa.text("'{}'"),
            )
        )
        batch_op.create_index(
            batch_op.f("ix_round_annotation_decisions_review_origin"),
            ["review_origin"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("round_annotation_decisions") as batch_op:
        batch_op.drop_index(batch_op.f("ix_round_annotation_decisions_review_origin"))
        batch_op.drop_column("error_tags")
        batch_op.drop_column("evidence_marking_seconds")
        batch_op.drop_column("active_review_seconds")
        batch_op.drop_column("review_origin")

    _merge_stage_duplicates_before_downgrade()
    with op.batch_alter_table("error_patterns") as batch_op:
        for suffix, _extra_cols, _clause in reversed(NEW_ACTIVE_INDEX_SPECS):
            batch_op.drop_index(f"uq_error_patterns_active_{suffix}")
        batch_op.drop_column("repeat_count_after_repair")
        batch_op.drop_column("attribution_method")
        batch_op.drop_column("field_role")
        batch_op.drop_column("causal_stage")
        batch_op.create_index(
            OLD_UNLABELED_INDEX,
            ["project_id", "task_type", "error_type"],
            unique=True,
            postgresql_where=sa.text("status = 'active' AND label_type IS NULL"),
            sqlite_where=sa.text("status = 'active' AND label_type IS NULL"),
        )
        batch_op.create_index(
            OLD_LABELED_INDEX,
            ["project_id", "task_type", "error_type", "label_type"],
            unique=True,
            postgresql_where=sa.text("status = 'active' AND label_type IS NOT NULL"),
            sqlite_where=sa.text("status = 'active' AND label_type IS NOT NULL"),
        )
