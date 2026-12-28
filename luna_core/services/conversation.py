"""Conversation surface service — CRUD over the persistent chat primitive.

Generic: any host app that exposes AI conversations over an API uses these.
Ownership is optional (``user_id``); when a caller passes ``user_id`` the
lookups enforce it, so a host with auth can scope conversations per user while a
domain-owned conversation (no owner) still works.
"""
from __future__ import annotations

import uuid

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from luna_core.models.conversation import Conversation, ConversationMessage, ConversationMessageRole


class ConversationNotFound(LookupError):
    pass


async def create_conversation(
    db: AsyncSession,
    *,
    user_id: uuid.UUID | None = None,
    title: str | None = None,
) -> Conversation:
    conversation = Conversation(user_id=user_id, title=title)
    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)
    return conversation


def title_pattern(q: str) -> str:
    """The LIKE pattern for a title search: the words typed, anywhere in the
    title, with LIKE's own wildcards escaped so «50%» finds «50%»."""
    escaped = q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


async def list_conversations(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    limit: int | None = None,
    offset: int = 0,
    q: str | None = None,
) -> list[Conversation]:
    """The user's conversations, most recently touched first. With limit
    the caller reads one page; a page shorter than limit is the last one.
    With ``q`` only the titles containing it (case-insensitive)."""
    stmt = (
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc())
    )
    if q and q.strip():
        stmt = stmt.where(Conversation.title.ilike(title_pattern(q), escape="\\"))
    if limit is not None:
        stmt = stmt.limit(limit).offset(offset)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_conversation(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    *,
    user_id: uuid.UUID | None = None,
) -> Conversation:
    """Fetch a conversation. When ``user_id`` is given, enforce ownership (a
    mismatched or null owner is treated as not-found — no cross-tenant leak)."""
    conversation = await db.get(Conversation, conversation_id)
    if conversation is None:
        raise ConversationNotFound(str(conversation_id))
    if user_id is not None and conversation.user_id != user_id:
        raise ConversationNotFound(str(conversation_id))
    return conversation


async def update_conversation_title(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    *,
    title: str | None,
    user_id: uuid.UUID | None = None,
) -> Conversation:
    conversation = await get_conversation(db, conversation_id, user_id=user_id)
    conversation.title = title
    await db.commit()
    await db.refresh(conversation)
    return conversation


async def delete_conversation(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    *,
    user_id: uuid.UUID | None = None,
) -> None:
    """Delete a conversation (ownership-checked). Its messages, tool approvals and
    routing rows cascade away via their FKs."""
    conversation = await get_conversation(db, conversation_id, user_id=user_id)
    await db.delete(conversation)
    await db.commit()


async def list_messages(
    db: AsyncSession,
    conversation_id: uuid.UUID,
    *,
    user_id: uuid.UUID | None = None,
    include_partial: bool = False,
) -> list[ConversationMessage]:
    """Messages of a conversation in sequence order. Ownership is checked first
    when ``user_id`` is given. Partial rows (an interrupted assistant turn) are
    excluded by default."""
    await get_conversation(db, conversation_id, user_id=user_id)
    stmt = select(ConversationMessage).where(
        ConversationMessage.conversation_id == conversation_id
    )
    if not include_partial:
        stmt = stmt.where(ConversationMessage.is_partial.is_(False))
    stmt = stmt.order_by(ConversationMessage.sequence)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def last_user_message(
    db: AsyncSession, conversation_id: uuid.UUID
) -> ConversationMessage | None:
    """The last thing the user said or sent. Tool results and context notes
    ride the user's role too, and are not theirs."""
    return await db.scalar(
        select(ConversationMessage)
        .where(
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.role == ConversationMessageRole.user,
            or_(*(ConversationMessage.content.contains([{"type": kind}]) for kind in _USERS_OWN)),
        )
        .order_by(ConversationMessage.sequence.desc())
        .limit(1)
    )


#: The blocks a user's own message is made of.
_USERS_OWN = ("text", "image", "video", "audio")


def _has_words(row: ConversationMessage) -> bool:
    return any(
        isinstance(b, dict) and b.get("type") == "text" and str(b.get("text") or "").strip()
        for b in row.content or []
    )


async def close_stopped_turn(db: AsyncSession, conversation_id: uuid.UUID) -> bool:
    """Settle the conversation after the user stopped its turn. Words that
    were streaming are the reply they chose to cut there: the partial row
    becomes final and shows in the thread. A partial with only reasoning is no
    reply and goes — kept, it stood as the last answer. With no words, the
    user's message is marked ``stopped``: it still waits for its answer.
    Returns whether it does."""
    asked = await last_user_message(db, conversation_id)
    partials = await db.scalars(
        select(ConversationMessage).where(
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.is_partial.is_(True),
            ConversationMessage.sequence > (asked.sequence if asked else 0),
        )
    )
    said = False
    for row in partials.all():
        if _has_words(row):
            row.is_partial = False
            said = True
        else:
            await db.delete(row)
    if asked is not None:
        asked.stopped = not said
    await db.commit()
    return asked is not None and not said
