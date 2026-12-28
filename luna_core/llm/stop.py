"""The user's stop, looked for while something else is awaited.

``abort_key`` holds it. A stop is only as quick as the next look: one checked
at each token waits out every stretch with none — a model thinking in silence,
a tool reading photos — with the composer still held by the turn.
"""
from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable
from typing import Any

from redis.asyncio import Redis

from luna_core.llm.base import AbortSignalError, abort_key

#: How often a wait looks for the stop.
STOP_POLL_S = 0.5


async def stop_asked(redis: Redis | None, run_id: uuid.UUID | str) -> bool:
    """Whether the user asked this run to stop."""
    return redis is not None and bool(await redis.get(abort_key(run_id)))


async def unless_stopped(redis: Redis | None, run_id: uuid.UUID, node_id: str, work: Awaitable[Any]) -> Any:
    """``work``'s result, or ``AbortSignalError`` as soon as the user stops the
    run; ``work`` is cancelled then."""
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=STOP_POLL_S)
            if done:
                return task.result()
            if await stop_asked(redis, run_id):
                raise AbortSignalError(run_id, node_id)
    finally:
        await _drop(task)


async def ticking(stream: Any) -> AsyncIterator[Any]:
    """``stream``'s events, with a ``None`` for every ``STOP_POLL_S`` that
    brings none, so the reader gets to look for the stop. A reader that leaves
    early closes it (``aclose``), which drops the read in progress."""
    events = stream.__aiter__()
    task: asyncio.Future[Any] | None = None
    try:
        while True:
            task = asyncio.ensure_future(events.__anext__())
            while not (await asyncio.wait({task}, timeout=STOP_POLL_S))[0]:
                yield None
            try:
                event = task.result()
            except StopAsyncIteration:
                return
            yield event
    finally:
        if task is not None:
            await _drop(task)


async def _drop(task: asyncio.Future[Any]) -> None:
    if task.done():
        return
    task.cancel()
    # What it raises on its way out is nobody's to read.
    await asyncio.gather(task, return_exceptions=True)


__all__ = ["STOP_POLL_S", "stop_asked", "ticking", "unless_stopped"]
