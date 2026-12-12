"""A stop reaches a compaction in progress, and a stopped turn's message can
be answered later without being stored again."""
from __future__ import annotations

import asyncio
import uuid

import pytest

from luna_core.engine import chat
from luna_core.llm.base import AbortSignalError, abort_key
from luna_core.schemas.conversation import SendMessageRequest


class _Redis:
    def __init__(self) -> None:
        self.keys: dict[str, str] = {}

    async def get(self, key: str):
        return self.keys.get(key)


@pytest.mark.asyncio
async def test_a_stop_during_compaction_ends_it(monkeypatch):
    monkeypatch.setattr(chat, "_ABORT_POLL_S", 0.01)
    redis, conv = _Redis(), uuid.uuid4()
    cancelled = asyncio.Event()

    async def slow():
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def stop_soon():
        await asyncio.sleep(0.05)
        redis.keys[abort_key(conv)] = "1"

    asyncio.ensure_future(stop_soon())
    with pytest.raises(AbortSignalError):
        await chat._unless_aborted(redis, conv, slow())
    await asyncio.sleep(0)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_without_a_stop_the_compaction_result_comes_back(monkeypatch):
    monkeypatch.setattr(chat, "_ABORT_POLL_S", 0.01)

    async def quick():
        await asyncio.sleep(0.03)
        return {"type": "compaction"}

    assert await chat._unless_aborted(_Redis(), uuid.uuid4(), quick()) == {"type": "compaction"}


def test_answer_last_takes_no_words_and_words_still_required_without_it():
    assert SendMessageRequest(answer_last=True).answer_last
    with pytest.raises(ValueError):
        SendMessageRequest(answer_last=True, new_message="hola")
    with pytest.raises(ValueError):
        SendMessageRequest()


def test_a_call_left_without_its_result_is_closed_before_the_next_turn():
    history = [
        {"role": "user", "content": [{"type": "text", "text": "Hacé el plan"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "create_crop_plan", "input": {}},
                                          {"type": "tool_use", "id": "c2", "name": "find", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c2", "content": "ok"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Listo"}]},
        {"role": "user", "content": [{"type": "text", "text": "Responde de vuelta."}]},
    ]
    out = chat._close_orphan_calls(history)
    results = [b["tool_use_id"] for b in out[2]["content"]]
    assert results == ["c1", "c2"] and len(out) == 5


def test_a_closed_history_is_left_as_it_is():
    history = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c2", "name": "find", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c2", "content": "ok"}]},
    ]
    assert chat._close_orphan_calls(history) == history
