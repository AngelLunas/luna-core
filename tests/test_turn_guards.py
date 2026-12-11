"""Guards around a chat turn: what it may carry, one at a time per conversation,
and the side call that titles it.

- A turn over the caps is refused BEFORE anything runs or is stored, with a
  stable code (and the figures) the client words for the user — who gets their
  message back to fix.
- Two turns over the same conversation both paid a full model call and
  interleaved their messages; the second is now refused while the first runs.
- A turn's end is announced on its channel, so a client whose request died
  under a turn still running learns when it is over.
- The title came from the answering agent's own model (a large one, for some
  agents) and its usage was ledgered under a random scope nobody could
  attribute; it now runs on the provider's fast model, under the conversation.
"""
from __future__ import annotations

import json
import uuid

import pytest
from fastapi import HTTPException

from luna_core.core.config import settings
from luna_core.engine.emitter import max_seq_key, run_event_channel
from luna_core.models.event import RunEventType
from luna_core.routers.conversations import _check_turn_size, _turn_in_progress
from luna_core.services import auto_title
from luna_core.services.turn_lock import conversation_turn, turn_lock_key, turn_running


def test_a_message_over_the_cap_is_refused_with_its_figures():
    _check_turn_size("x" * settings.chat_max_message_chars, settings.chat_max_attachments)
    with pytest.raises(HTTPException) as exc:
        _check_turn_size("x" * (settings.chat_max_message_chars + 1), 0)
    assert exc.value.status_code == 422
    assert exc.value.detail["code"] == "message_too_long"
    assert exc.value.detail["limit"] == settings.chat_max_message_chars
    assert exc.value.detail["count"] == settings.chat_max_message_chars + 1
    assert exc.value.detail["message"]


def test_too_many_attachments_are_refused():
    with pytest.raises(HTTPException) as exc:
        _check_turn_size("hola", settings.chat_max_attachments + 1)
    assert exc.value.detail["code"] == "too_many_attachments"
    assert exc.value.detail["limit"] == settings.chat_max_attachments


def test_a_busy_conversation_refuses_with_a_code():
    exc = _turn_in_progress()
    assert exc.status_code == 409 and exc.detail["code"] == "turn_in_progress"


class _Redis:
    def __init__(self):
        self.store: dict[str, str] = {}
        self.published: list[tuple[str, dict]] = []
        self.publish_error: Exception | None = None

    async def set(self, key, value, *, nx=False, ex=None):
        if nx and key in self.store:
            return None
        self.store[key] = str(value)
        return True

    async def get(self, key):
        value = self.store.get(key)
        return value.encode() if value is not None else None

    async def delete(self, key):
        self.store.pop(key, None)

    async def exists(self, key):
        return int(key in self.store)

    async def publish(self, channel, message):
        if self.publish_error is not None:
            raise self.publish_error
        self.published.append((channel, json.loads(message)))


@pytest.mark.asyncio
async def test_one_turn_at_a_time_per_conversation():
    redis = _Redis()
    conversation, other = uuid.uuid4(), uuid.uuid4()
    async with conversation_turn(redis, conversation, ttl_seconds=60) as first:
        assert first
        async with conversation_turn(redis, conversation, ttl_seconds=60) as second:
            assert not second
        # Another conversation is not held up.
        async with conversation_turn(redis, other, ttl_seconds=60) as elsewhere:
            assert elsewhere
        # The refused caller did not release the holder's lock.
        assert turn_lock_key(conversation) in redis.store
    assert turn_lock_key(conversation) not in redis.store
    async with conversation_turn(redis, conversation, ttl_seconds=60) as again:
        assert again


@pytest.mark.asyncio
async def test_a_lock_taken_over_after_expiry_is_not_released_by_the_old_holder():
    redis = _Redis()
    conversation = uuid.uuid4()
    async with conversation_turn(redis, conversation, ttl_seconds=60) as held:
        assert held
        redis.store[turn_lock_key(conversation)] = "someone-else"  # expired, retaken
    assert redis.store[turn_lock_key(conversation)] == "someone-else"
    # The turn holding the lock now is still running: its end is its own.
    assert redis.published == []


@pytest.mark.asyncio
async def test_the_end_of_a_turn_is_announced_after_its_last_delta():
    redis = _Redis()
    conversation = uuid.uuid4()
    async with conversation_turn(redis, conversation, ttl_seconds=60) as held:
        assert held
        assert await turn_running(redis, conversation)
        redis.store[max_seq_key(conversation)] = "41"  # the turn's deltas
    assert not await turn_running(redis, conversation)
    [(channel, frame)] = redis.published
    assert channel == run_event_channel(conversation)
    assert frame["event_type"] == RunEventType.turn_ended.value
    assert frame["payload"] == {"conversation_id": str(conversation)}
    assert frame["sequence"] == 42


@pytest.mark.asyncio
async def test_a_turn_that_fails_is_announced_too():
    redis = _Redis()
    conversation = uuid.uuid4()
    with pytest.raises(RuntimeError):
        async with conversation_turn(redis, conversation, ttl_seconds=60):
            raise RuntimeError("provider down")
    assert [f["event_type"] for _, f in redis.published] == [RunEventType.turn_ended.value]
    # …and says it failed, so the client shows it instead of waiting.
    assert redis.published[0][1]["payload"]["failed"] is True


@pytest.mark.asyncio
async def test_a_stop_or_a_refusal_is_not_a_failure():
    from starlette.exceptions import HTTPException

    from luna_core.llm.base import AbortSignalError

    for exc in (AbortSignalError("run", "chat"), HTTPException(409)):
        redis = _Redis()
        conversation = uuid.uuid4()
        with pytest.raises(type(exc)):
            async with conversation_turn(redis, conversation, ttl_seconds=60):
                raise exc
        assert "failed" not in redis.published[0][1]["payload"]


@pytest.mark.asyncio
async def test_a_refused_caller_announces_nothing():
    redis = _Redis()
    conversation = uuid.uuid4()
    async with conversation_turn(redis, conversation, ttl_seconds=60):
        async with conversation_turn(redis, conversation, ttl_seconds=60) as second:
            assert not second
        assert redis.published == []
    assert len(redis.published) == 1


@pytest.mark.asyncio
async def test_a_failed_announcement_leaves_the_turn_as_it_ended():
    redis = _Redis()
    redis.publish_error = ConnectionError("redis gone")
    conversation = uuid.uuid4()
    async with conversation_turn(redis, conversation, ttl_seconds=60) as held:
        assert held
    assert not await turn_running(redis, conversation)


class _Router:
    def __init__(self, fast):
        self.fast = fast
        self.calls: list[dict] = []

    async def fast_model(self, _provider_id):
        if isinstance(self.fast, Exception):
            raise self.fast
        return self.fast

    async def complete(self, **kwargs):
        self.calls.append(kwargs)
        return [{"type": "text", "text": "Riego de la semana"}]


@pytest.mark.asyncio
async def test_the_title_runs_on_the_fast_model_and_counts_against_the_conversation():
    router = _Router("small-model")
    model = await auto_title._title_model(router, uuid.uuid4(), "large-model")
    assert model == "small-model"
    conversation = uuid.uuid4()
    text = await auto_title._generate_title(
        router, uuid.uuid4(), model, "¿riego hoy?", scope_id=conversation
    )
    assert text == "Riego de la semana"
    call = router.calls[0]
    assert call["model"] == "small-model"
    assert call["make_io"](None).scope_id == conversation
    assert call["run_id"] != conversation
    # The message is data to name, not a question to the titler.
    assert call["messages"][0]["content"][0]["text"] == "<message>\n¿riego hoy?\n</message>"
    assert call["output_schema"]["required"] == ["title"]


@pytest.mark.asyncio
async def test_a_structured_answer_gives_the_title_alone():
    class Structured(_Router):
        async def complete(self, **kwargs):
            return [{"type": "text", "text": '{"title": "Riego con CalMag"}'}]

    text = await auto_title._generate_title(
        Structured("small"), uuid.uuid4(), "small", "¿cuánto CalMag?", scope_id=uuid.uuid4()
    )
    assert text == "Riego con CalMag"


@pytest.mark.asyncio
async def test_without_a_fast_model_the_title_keeps_the_callers_model():
    assert await auto_title._title_model(_Router(None), uuid.uuid4(), "large") == "large"
    assert await auto_title._title_model(_Router(RuntimeError("down")), uuid.uuid4(), "large") == "large"


def test_a_sub_agent_streams_on_its_scope_but_its_usage_counts_for_the_caller():
    from luna_core.engine.chat import _EphemeralIO
    from luna_core.services.usage import usage_scope

    own, caller, run = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    io = _EphemeralIO(None, own, usage_scope_id=caller)
    assert io.scope_id == own
    assert usage_scope(io, run) == caller
    # Without a caller scope: the IO's own scope, then the run id.
    assert usage_scope(_EphemeralIO(None, own), run) == own
    assert usage_scope(object(), run) == run
