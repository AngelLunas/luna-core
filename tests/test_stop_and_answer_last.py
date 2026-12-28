"""A stop reaches a compaction in progress, and a stopped turn's message can
be answered later without being stored again."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine import chat
from luna_core.engine.agent import AgentRunner
from luna_core.llm import stop
from luna_core.llm.base import AbortSignalError, abort_key
from luna_core.mcp.system_tools import SystemTool
from luna_core.schemas.conversation import SendMessageRequest


@pytest.fixture(autouse=True)
def _quick_looks(monkeypatch):
    monkeypatch.setattr(stop, "STOP_POLL_S", 0.01)


class _Redis:
    def __init__(self) -> None:
        self.keys: dict[str, str] = {}

    async def get(self, key: str):
        return self.keys.get(key)


def _stop_soon(redis: _Redis, run_id: uuid.UUID, after: float = 0.05) -> None:
    async def _go():
        await asyncio.sleep(after)
        redis.keys[abort_key(run_id)] = "1"

    asyncio.ensure_future(_go())


@pytest.mark.asyncio
async def test_a_stop_during_a_wait_ends_it():
    redis, conv = _Redis(), uuid.uuid4()
    cancelled = asyncio.Event()

    async def slow():
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    _stop_soon(redis, conv)
    with pytest.raises(AbortSignalError):
        await stop.unless_stopped(redis, conv, "chat", slow())
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_without_a_stop_the_result_comes_back():
    async def quick():
        await asyncio.sleep(0.03)
        return {"type": "compaction"}

    assert await stop.unless_stopped(_Redis(), uuid.uuid4(), "chat", quick()) == {"type": "compaction"}


@pytest.mark.asyncio
async def test_a_silent_stream_still_lets_its_reader_look_for_the_stop():
    async def model():
        yield "a"
        await asyncio.sleep(0.05)
        yield "b"

    seen = [e async for e in stop.ticking(model())]
    assert [e for e in seen if e is not None] == ["a", "b"] and None in seen


@pytest.mark.asyncio
async def test_a_reader_that_leaves_drops_the_read_in_progress():
    dropped = asyncio.Event()

    async def model():
        try:
            await asyncio.sleep(5)
            yield "never"
        finally:
            dropped.set()

    events = stop.ticking(model())
    assert await anext(events) is None
    await events.aclose()
    assert dropped.is_set()


@pytest.mark.asyncio
async def test_a_stream_that_fails_fails_its_reader():
    async def model():
        yield "a"
        raise ValueError("broken")

    with pytest.raises(ValueError):
        [e async for e in stop.ticking(model())]


class _IO:
    def __init__(self) -> None:
        self.saved: list[list[dict]] = []

    async def emit(self, *_a, **_kw):
        return None

    async def save_message(self, *, node_id, role, content, **_kw):
        self.saved.append(content)


def _tool(name: str, handler, **kw) -> SystemTool:
    return SystemTool(name=name, description="", input_schema={"type": "object"}, handler=handler, scope="catalog", **kw)


async def _run(tools: list[SystemTool], redis: _Redis, run_id: uuid.UUID, **kw):
    io = _IO()
    calls = [{"type": "tool_use", "id": t.name, "name": t.name, "input": {}} for t in tools]
    try:
        await AgentRunner(None, None)._execute_tool_uses(
            calls, decisions=kw.pop("decisions", None), system_by_name={t.name: t for t in tools},
            call_context={"redis": redis, "scope_id": run_id}, emitter=io, node_id="chat", **kw,
        )
    except AbortSignalError:
        return True, io.saved
    return False, io.saved


def _waits(done: list[str], name: str, seconds: float = 0.1):
    async def handler(_args, *, call_context):
        await asyncio.sleep(seconds)
        done.append(name)
        return {"ran": name}

    return handler


@pytest.mark.asyncio
async def test_a_stop_drops_a_read_and_keeps_what_was_written_before_it():
    redis, conv, done = _Redis(), uuid.uuid4(), []
    _stop_soon(redis, conv)
    stopped, saved = await _run([
        _tool("write", _waits(done, "write", 0)), _tool("look", _waits(done, "look", 5), reads_only=True),
        _tool("write_more", _waits(done, "write_more", 0)),
    ], redis, conv)
    assert stopped and done == ["write"]
    [results] = saved
    assert [(b["tool_use_id"], bool(b.get("is_error"))) for b in results] == [
        ("write", False), ("look", True), ("write_more", True)]


@pytest.mark.asyncio
async def test_a_stop_lets_a_write_finish():
    redis, conv, done = _Redis(), uuid.uuid4(), []
    _stop_soon(redis, conv, 0.02)
    stopped, saved = await _run([
        _tool("write", _waits(done, "write")), _tool("look", _waits(done, "look"), reads_only=True)], redis, conv)
    assert stopped and done == ["write"]
    assert not saved[0][0].get("is_error") and saved[0][1]["is_error"]


@pytest.mark.asyncio
async def test_the_calls_that_close_a_reply_already_read_run_in_spite_of_a_stop():
    redis, conv, done = _Redis(), uuid.uuid4(), []
    redis.keys[abort_key(conv)] = "1"
    stopped, _saved = await _run([_tool("note", _waits(done, "note", 0), quiet=True)], redis, conv)
    assert not stopped and done == ["note"]


@pytest.mark.asyncio
async def test_a_call_the_user_approved_runs_in_spite_of_a_stop():
    redis, conv, done = _Redis(), uuid.uuid4(), []
    redis.keys[abort_key(conv)] = "1"
    approved = SimpleNamespace(status="approved", reason=None, tool_input={})
    stopped, _saved = await _run(
        [_tool("card", _waits(done, "card", 0))], redis, conv, decisions={"card": approved})
    assert not stopped and done == ["card"]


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
