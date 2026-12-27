from sqlalchemy import ForeignKey, Index, Integer, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column

from al_medlit.core.database import Base
from al_medlit.core.models import IntPrimaryKeyMixin, TimestampMixin
from al_medlit.core.types import JSONType


def _active_error_pattern_unique_indexes() -> tuple[Index, ...]:
    specs = (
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
    return tuple(
        Index(
            f"uq_error_patterns_active_{suffix}",
            "project_id",
            "task_type",
            "error_type",
            *extra_cols,
            unique=True,
            postgresql_where=text(f"status = 'active' AND {clause}"),
            sqlite_where=text(f"status = 'active' AND {clause}"),
        )
        for suffix, extra_cols, clause in specs
    )


class ErrorPattern(Base, IntPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "error_patterns"
    __table_args__ = _active_error_pattern_unique_indexes()

    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)

    # entity, relation, doc_label, structured_record, concept_linking, etc.
    task_type: Mapped[str] = mapped_column(String(80), index=True)
    error_type: Mapped[str] = mapped_column(String(120), index=True)
    label_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    causal_stage: Mapped[str | None] = mapped_column(String(120), nullable=True)
    field_role: Mapped[str | None] = mapped_column(String(60), nullable=True)
    attribution_method: Mapped[str] = mapped_column(
        String(60),
        default="rule_diff",
        server_default="rule_diff",
    )
    repeat_count_after_repair: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
    )

    description: Mapped[str] = mapped_column(Text)
    example_count: Mapped[int] = mapped_column(Integer, default=1)
    severity: Mapped[str] = mapped_column(String(50), default="medium")
    detected_from: Mapped[str] = mapped_column(String(120), default="manual")
    status: Mapped[str] = mapped_column(String(50), default="active")

    example_ids: Mapped[list] = mapped_column(JSONType, default=list)
    metadata_: Mapped[dict] = mapped_column("metadata", JSONType, default=dict)


class GuidelineAtom(Base, IntPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "guideline_atoms"

    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    guideline_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("guideline_versions.id"),
        nullable=True,
        index=True,
    )
    error_pattern_id: Mapped[int | None] = mapped_column(
        ForeignKey("error_patterns.id"),
        nullable=True,
        index=True,
    )

    task_type: Mapped[str] = mapped_column(String(80), index=True)
    error_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    rule_text: Mapped[str] = mapped_column(Text)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)

    positive_examples: Mapped[list] = mapped_column(JSONType, default=list)
    negative_examples: Mapped[list] = mapped_column(JSONType, default=list)
    applies_to: Mapped[list] = mapped_column(JSONType, default=list)

    # pending, accepted, rejected
    status: Mapped[str] = mapped_column(String(50), default="pending")
    approved_by: Mapped[str | None] = mapped_column(String(120), nullable=True)


class TrainingAction(Base, IntPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "training_actions"

    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    error_pattern_id: Mapped[int | None] = mapped_column(
        ForeignKey("error_patterns.id"),
        nullable=True,
        index=True,
    )
    guideline_atom_id: Mapped[int | None] = mapped_column(
        ForeignKey("guideline_atoms.id"),
        nullable=True,
        index=True,
    )

    action_type: Mapped[str] = mapped_column(String(120), index=True)
    target_model: Mapped[str] = mapped_column(String(255))
    example_ids: Mapped[list] = mapped_column(JSONType, default=list)

    priority: Mapped[str] = mapped_column(String(50), default="medium")
    status: Mapped[str] = mapped_column(String(50), default="planned")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class MicroQuestionTemplate(Base, IntPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "micro_question_templates"

    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id"),
        nullable=True,
        index=True,
    )
    guideline_atom_id: Mapped[int | None] = mapped_column(
        ForeignKey("guideline_atoms.id"),
        nullable=True,
        index=True,
    )

    error_type: Mapped[str] = mapped_column(String(120), index=True)
    target_annotation_type: Mapped[str] = mapped_column(String(80), default="entity")
    question_text: Mapped[str] = mapped_column(Text)
    answer_options: Mapped[list] = mapped_column(JSONType, default=list)
    status: Mapped[str] = mapped_column(String(50), default="active")
