"""One turn at a time per conversation, and how many a user has running.

Two turns running over the same conversation both load the same history, both
pay for a full model call, and interleave their messages in the transcript.
``conversation_turn`` holds a Redis lock for the length of a turn (a send, an
approval decision and the resume it triggers); a caller that does not get it
refuses the request instead of waiting. The TTL only matters when the process
holding the lock dies mid-turn: the lock is otherwise released on exit.

Releasing the lock publishes ``turn_ended`` on the conversation's channel, and
``turn_running`` reads whether the lock is held. Together they let a client
whose turn request died without an answer (the connection cut under it, the
server still running the turn) tell a turn still running from one that never
started or already ended, and learn when it does end.

With an ``owner_id``, the lock is also listed under its user, so a host can
count the turns one account has running across all its conversations
(``active_turns``) — the lock per conversation does not stop ten conversations
running at once. A listed lock whose key has expired (its process died) is not
counted, and is dropped when next counted.
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from redis.asyncio import Redis

from luna_core.engine.emitter import max_seq_key, publish_run_event
from luna_core.models.event import RunEventType

logger = logging.getLogger(__name__)


def turn_lock_key(conversation_id: uuid.UUID) -> str:
    return f"conversation_turn_lock:{conversation_id}"


def user_turns_key(owner_id: uuid.UUID) -> str:
    return f"user_turns:{owner_id}"


def _text(value: object) -> str | None:
    return value.decode() if isinstance(value, bytes) else value  # type: ignore[return-value]


async def _announce_end(redis: Redis, conversation_id: uuid.UUID, *, failed: bool = False) -> None:
    """``turn_ended`` on the conversation's channel, one above its high-water
    mark so it sorts after the turn's last delta. Best-effort: the turn is
    already over, and a failed publish must not replace its outcome."""
    try:
        raw = _text(await redis.get(max_seq_key(conversation_id)))
        try:
            current = int(raw) if raw else 0
        except ValueError:
            current = 0
        await publish_run_event(
            redis,
            conversation_id,
            RunEventType.turn_ended,
            "chat",
            # ``failed``: the turn ended on an error, so the client says so
            # instead of waiting on a reply that never comes.
            {"conversation_id": str(conversation_id), **({"failed": True} if failed else {})},
            current + 1,
        )
    except Exception:  # noqa: BLE001
        logger.warning("turn_ended not published for %s", conversation_id, exc_info=True)


@asynccontextmanager
async def conversation_turn(
    redis: Redis,
    conversation_id: uuid.UUID,
    *,
    ttl_seconds: int,
    owner_id: uuid.UUID | None = None,
) -> AsyncIterator[bool]:
    """Yield whether this caller holds the conversation's turn lock. Released
    on exit only by its holder (a lock that expired and was taken by another
    turn is left alone), and its end announced unless another turn holds the
    lock by then."""
    key = turn_lock_key(conversation_id)
    token = uuid.uuid4().hex
    acquired = bool(await redis.set(key, token, nx=True, ex=ttl_seconds))
    listed = acquired and owner_id is not None
    if listed:
        await redis.sadd(user_turns_key(owner_id), key)
        await redis.expire(user_turns_key(owner_id), ttl_seconds)
    failed = False
    try:
        yield acquired
    except Exception as exc:
        # A stop the user asked for is not a failure; anything else that ends
        # the turn is, and it is logged here with its conversation — a turn
        # that died after compacting left no trace of why.
        from starlette.exceptions import HTTPException

        from luna_core.llm.base import AbortSignalError

        # A refusal (409, 422) answers the request before any turn runs.
        failed = not isinstance(exc, (AbortSignalError, HTTPException))
        if failed:
            logger.exception("turn failed for conversation %s", conversation_id)
        raise
    finally:
        if listed:
            await redis.srem(user_turns_key(owner_id), key)
        if acquired:
            holder = _text(await redis.get(key))
            if holder == token:
                await redis.delete(key)
            if holder in (token, None):
                await _announce_end(redis, conversation_id, failed=failed)


async def turn_running(redis: Redis, conversation_id: uuid.UUID) -> bool:
    """Whether a turn of the conversation holds its lock right now."""
    return bool(await redis.exists(turn_lock_key(conversation_id)))


async def active_turns(redis: Redis, owner_id: uuid.UUID) -> int:
    """How many turns ``owner_id`` has running right now."""
    listing = user_turns_key(owner_id)
    count = 0
    for member in await redis.smembers(listing):
        key = _text(member)
        if await redis.exists(key):
            count += 1
        else:
            await redis.srem(listing, key)
    return count


__all__ = [
    "active_turns",
    "conversation_turn",
    "turn_lock_key",
    "turn_running",
    "user_turns_key",
]
