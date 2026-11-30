"""run_event_type — add ``turn_ended``

``turn_ended`` rides a conversation's pub/sub channel only, but the Postgres
enum must not drift from the Python enum (see 0020).

Downgrade is a no-op: Postgres cannot drop enum values.

Revision ID: 0033_turn_ended_event_type
Revises: 0032_code_purpose
"""
from __future__ import annotations

from alembic import op

revision = "0033_turn_ended_event_type"
down_revision = "0032_code_purpose"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TYPE core.run_event_type ADD VALUE IF NOT EXISTS 'turn_ended'")


def downgrade() -> None:
    pass
