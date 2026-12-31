"""A stream that opens and then goes quiet ends the turn: the SDK never sees a
server's keep-alive pings, so they hold its read timeout off forever and the
user waits on a turn that will not come. The watchdog ends it after a quiet
spell or past the call's cap; the router tries once more, then the fallback."""
from __future__ import annotations

import asyncio

import pytest

from luna_core.llm.base import LLMStreamStalled, calls_within
from luna_core.llm.providers.generic import _watched
from tests.test_llm_router_retry import _FakeProvider, _call, _router


class _Stream:
    """Events with a delay before each; ``close`` is recorded."""

    def __init__(self, delays: list[float]) -> None:
        self._delays = list(delays)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._delays:
            raise StopAsyncIteration
        await asyncio.sleep(self._delays.pop(0))
        return "event"

    async def close(self):
        self.closed = True


async def _drain(stream, **kw):
    return [e async for e in _watched(stream, **kw)]


@pytest.mark.asyncio
async def test_a_healthy_stream_passes_every_event_through():
    assert await _drain(_Stream([0.01, 0.01, 0.01]), idle_s=1, total_s=5) == ["event"] * 3


@pytest.mark.asyncio
async def test_a_stream_that_goes_quiet_is_stalled_and_closed():
    stream = _Stream([0.01, 5])
    with pytest.raises(LLMStreamStalled, match="no event"):
        await _drain(stream, idle_s=0.1, total_s=5)
    assert stream.closed


@pytest.mark.asyncio
async def test_a_stream_that_never_ends_is_cut_at_the_cap():
    # Events keep coming, each inside the quiet limit, but the call has a cap.
    with pytest.raises(LLMStreamStalled, match="no end"):
        await _drain(_Stream([0.05] * 100), idle_s=1, total_s=0.3)


@pytest.mark.asyncio
async def test_a_run_can_leave_its_calls_less_than_the_setting():
    with calls_within(0.3), pytest.raises(LLMStreamStalled, match="no end"):
        await asyncio.create_task(_drain(_Stream([0.05] * 100), idle_s=1))
    assert await _drain(_Stream([0.05] * 10), idle_s=1) == ["event"] * 10


@pytest.mark.asyncio
async def test_a_stall_is_tried_once_more_on_the_same_provider():
    prov = _FakeProvider([LLMStreamStalled("quiet"), None])
    assert await _call(_router(prov)) == [{"type": "text", "text": "ok"}]
    assert prov.calls == 2


@pytest.mark.asyncio
async def test_a_second_stall_leaves_the_provider_for_its_fallback():
    # Not three retries of a whole quiet spell each: the second stall raises,
    # and complete() hands the turn to the fallback (none configured here).
    prov = _FakeProvider([LLMStreamStalled("quiet"), LLMStreamStalled("quiet"), None])
    with pytest.raises(LLMStreamStalled):
        await _call(_router(prov))
    assert prov.calls == 2


# --- a Responses stream the server gives up on is a failure, never an empty answer
import uuid  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from luna_core.llm.providers.generic import GenericProvider  # noqa: E402


class _Redis:
    async def exists(self, *_):
        return 0

    async def delete(self, *_):
        return 0


class _Events:
    def __init__(self, events):
        self._events = list(events)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)


def _provider(events):
    prov = GenericProvider(api_key="x", base_url="http://x/v1")
    saved = []

    async def create(**_req):
        return _Events(events)

    async def emit(*_a, **_k):
        return 1

    async def nothing(*_a, **_k):
        return None

    async def save_partial(text_parts, *_a, **_k):
        saved.append("".join(text_parts))

    async def no_images(*_a, **_k):
        return {}

    prov._chat_client = SimpleNamespace(responses=SimpleNamespace(create=create))
    prov._emit = emit
    prov._write_inflight_meta = nothing
    prov._save_partial_blocks = save_partial
    prov._resolve_image_urls = no_images
    return prov, saved


async def _turn(prov):
    return await prov._complete_via_responses(
        messages=[], system="", tools=[], model="gpt-5.6-luna", run_id=uuid.uuid4(), node_id="n",
        redis=_Redis(), make_io=None, image_resolver=None, builtin_tools=None,
    )


@pytest.mark.asyncio
async def test_a_failed_response_raises_with_its_reason():
    failed = SimpleNamespace(type="response.failed", response=SimpleNamespace(
        status="failed", error={"code": "server_error", "message": "boom"}, incomplete_details=None))
    prov, _ = _provider([SimpleNamespace(type="response.in_progress"), failed])
    with pytest.raises(LLMStreamStalled, match="failed.*server_error"):
        await _turn(prov)


@pytest.mark.asyncio
async def test_a_stream_closed_with_no_end_raises_and_keeps_what_streamed_as_partial():
    # The production case: 18 minutes, then the stream closed — it was saved
    # as an empty assistant turn and the planner said «no plan».
    prov, saved = _provider([
        SimpleNamespace(type="response.in_progress"),
        SimpleNamespace(type="response.output_text.delta", delta="Hola"),
    ])
    prov._push_stream = lambda *_a, **_k: _none()
    prov._next_delta_sequence = lambda *_a, **_k: _one()
    import luna_core.llm.providers.generic as g

    async def publish(*_a, **_k):
        return None

    g_publish, g.publish_run_event = g.publish_run_event, publish
    try:
        with pytest.raises(LLMStreamStalled, match="without completing"):
            await _turn(prov)
    finally:
        g.publish_run_event = g_publish
    assert saved == ["Hola"]


async def _none():
    return None


async def _one():
    return 1
