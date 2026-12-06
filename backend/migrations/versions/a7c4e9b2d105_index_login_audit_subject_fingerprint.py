"""Index login audit subject_fingerprint on admin_audit_events.

Revision ID: a7c4e9b2d105
Revises: f6a1d8c3e902
"""

import sqlalchemy as sa
from alembic import op

revision = "a7c4e9b2d105"
down_revision = "f6a1d8c3e902"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "admin_audit_events",
        sa.Column("subject_fingerprint", sa.String(length=64), nullable=True),
    )
    op.create_index(
        "ix_admin_audit_events_subject_fingerprint",
        "admin_audit_events",
        ["subject_fingerprint"],
        unique=False,
    )
    op.create_index(
        "ix_admin_audit_events_event_subject_created",
        "admin_audit_events",
        ["event_type", "subject_fingerprint", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_admin_audit_events_event_subject_created",
        table_name="admin_audit_events",
    )
    op.drop_index(
        "ix_admin_audit_events_subject_fingerprint",
        table_name="admin_audit_events",
    )
    op.drop_column("admin_audit_events", "subject_fingerprint")
