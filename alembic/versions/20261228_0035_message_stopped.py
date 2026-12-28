"""conversation_messages — add ``stopped``

A user's message whose answer they stopped before it said anything keeps
that on its row, so the thread can offer the answer whenever it is opened.

Revision ID: 0035_message_stopped
Revises: 0034_approval_ran_beside
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0035_message_stopped"
down_revision = "0034_approval_ran_beside"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversation_messages",
        sa.Column("stopped", sa.Boolean(), nullable=False, server_default="false"),
        schema="core",
    )


def downgrade() -> None:
    op.drop_column("conversation_messages", "stopped", schema="core")
