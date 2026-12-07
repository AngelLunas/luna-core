"""tool_approvals — add ``ran_beside``

The calls of a suspended turn that need no approval run when the turn
suspends; their results are kept on the turn's pending approvals so the
resume hands them back instead of running them twice.

Revision ID: 0034_approval_ran_beside
Revises: 0033_turn_ended_event_type
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0034_approval_ran_beside"
down_revision = "0033_turn_ended_event_type"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tool_approvals", sa.Column("ran_beside", JSONB, nullable=True), schema="core")


def downgrade() -> None:
    op.drop_column("tool_approvals", "ran_beside", schema="core")
