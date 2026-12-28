"""The conversation router re-dispatches a turn when a handoff changes the active
agent (a terminal ``route_to_*`` tool flips the host's routing), so a second agent
answers in the same request — and a single-agent host is never affected."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from luna_core.llm.base import AbortSignalError

from luna_core.llm.base import SYSTEM_CONTEXT_SPLIT
from luna_core.routers.conversations import (
    MAX_HANDOFF_HOPS,
    _augment_system_prompt,
    _call_context,
    _follow_handoffs,
    _resuming_agent,
)


class _Agent:
    def __init__(self, name: str) -> None:
        self.id = uuid.uuid4()
        self.name = name
        self.instructions = "x"


def _request(runner, resolver) -> SimpleNamespace:
    state = SimpleNamespace(chat_runner=runner, chat_agent_resolver=resolver)
    return SimpleNamespace(app=SimpleNamespace(state=state))


def _runner(calls: list[str]):
    async def send(**kw):
        calls.append(kw["agent"].name)
        assert kw["new_message"] is None  # continuation, no new user turn
        return f"answer from {kw['agent'].name}"

    return SimpleNamespace(send=send)


@pytest.mark.asyncio
async def test_single_agent_host_never_redispatches():
    orch = _Agent("orch")
    calls: list[str] = []

    async def resolver(_db, _convo):
        return orch

    request = _request(_runner(calls), resolver)
    convo = SimpleNamespace(id=uuid.uuid4())
    agent, result = await _follow_handoffs(
        None, request, convo, None, uuid.uuid4(), orch, "original"
    )
    assert agent is orch
    assert result == "original"  # untouched
    assert calls == []  # runner never re-invoked


@pytest.mark.asyncio
async def test_one_handoff_redispatches_to_new_agent():
    orch, doc = _Agent("orch"), _Agent("doc")
    seq = [doc, doc]  # handoff to doc, then stable
    calls: list[str] = []

    async def resolver(_db, _convo):
        return seq.pop(0)

    request = _request(_runner(calls), resolver)
    convo = SimpleNamespace(id=uuid.uuid4())
    agent, result = await _follow_handoffs(
        None, request, convo, None, uuid.uuid4(), orch, "answer from orch"
    )
    assert agent.name == "doc"
    assert result == "answer from doc"
    assert calls == ["doc"]  # exactly one re-dispatch


@pytest.mark.asyncio
async def test_a_hop_that_fails_answers_with_the_turn_before_it():
    # The receiving agent's call fails (a model that refuses the history, an
    # outage): the user's message and the last agent's reply are saved, so the
    # request answers with them instead of failing the send.
    onboarding, mentor = _Agent("onboarding"), _Agent("mentor")

    async def resolver(_db, _convo):
        return mentor

    async def send(**_kw):
        raise RuntimeError("400 prefill")

    request = _request(SimpleNamespace(send=send), resolver)
    agent, result = await _follow_handoffs(
        None, request, SimpleNamespace(id=uuid.uuid4()), None, uuid.uuid4(), onboarding, "the summary"
    )
    assert agent is onboarding
    assert result == "the summary"


@pytest.mark.asyncio
async def test_a_stop_during_a_hop_is_a_stop_and_not_a_failed_hop():
    onboarding, mentor = _Agent("onboarding"), _Agent("mentor")

    async def resolver(_db, _convo):
        return mentor

    async def send(**_kw):
        raise AbortSignalError(uuid.uuid4(), "chat")

    with pytest.raises(AbortSignalError):
        await _follow_handoffs(
            None, _request(SimpleNamespace(send=send), resolver), SimpleNamespace(id=uuid.uuid4()),
            None, uuid.uuid4(), onboarding, "the summary",
        )


@pytest.mark.asyncio
async def test_pingpong_is_capped():
    orch, doc = _Agent("orch"), _Agent("doc")
    flip = [doc, orch] * MAX_HANDOFF_HOPS * 2  # never stabilises
    calls: list[str] = []

    async def resolver(_db, _convo):
        return flip.pop(0)

    request = _request(_runner(calls), resolver)
    convo = SimpleNamespace(id=uuid.uuid4())
    _agent, _result = await _follow_handoffs(
        None, request, convo, None, uuid.uuid4(), orch, "x"
    )
    assert len(calls) == MAX_HANDOFF_HOPS  # bounded, no infinite loop


@pytest.mark.asyncio
async def test_hop_appends_handoff_preamble_to_system_prompt():
    # The continuation agent's transcript ends with the previous agent's
    # transfer call — the preamble is what stops it from narrating that voice.
    orch, doc = _Agent("orch"), _Agent("doc")
    seq = [doc, doc]
    prompts: list[str] = []

    async def send(**kw):
        prompts.append(kw["system_prompt"])
        return "answer from doc"

    async def resolver(_db, _convo):
        return seq.pop(0)

    request = _request(SimpleNamespace(send=send), resolver)
    convo = SimpleNamespace(id=uuid.uuid4())
    await _follow_handoffs(None, request, convo, None, uuid.uuid4(), orch, "x")
    assert len(prompts) == 1
    assert prompts[0].startswith("x\n\n[HANDOFF]")  # instructions kept, preamble appended
    assert "not by you" in prompts[0]


@pytest.mark.asyncio
async def test_an_openai_agent_gets_the_note_as_the_last_message_and_claude_does_not(monkeypatch):
    """2026-12-02: gpt-5.6-luna, handed a history that ended with the
    onboarding's own goodbye, answered nothing in 3 of 8 handoffs."""
    from luna_core.routers import conversations

    orch, mentor, doctor = _Agent("onboarding"), _Agent("mentor"), _Agent("doctor")
    openai = {mentor.id}

    async def background(_db, agent):
        return agent.id in openai

    async def last(_db, _cid):
        return 10

    async def silent(_db, _cid, _since):
        return False

    monkeypatch.setattr(conversations, "_reads_preamble_as_background", background)
    monkeypatch.setattr(conversations, "_last_sequence", last)
    monkeypatch.setattr(conversations, "_said_nothing", silent)
    for target, wants_note in ((mentor, True), (doctor, False)):
        seq = [target, target]
        notes: list = []

        async def send(**kw):
            notes.append(kw.get("trailing_note"))
            return "answer"

        async def resolver(_db, _convo):
            return seq.pop(0)

        request = _request(SimpleNamespace(send=send), resolver)
        await _follow_handoffs(object(), request, SimpleNamespace(id=uuid.uuid4()), None, uuid.uuid4(), orch, "x")
        assert len(notes) == 1
        if wants_note:
            assert notes[0].startswith("[HANDOFF]")  # the preamble rides the note
            assert "[From the app, not from the grower]" in notes[0]
            assert "Write your message to the grower now" in notes[0]
        else:
            assert notes[0] is None


@pytest.mark.asyncio
async def test_a_silent_continuation_is_tried_once_more(monkeypatch):
    from luna_core.routers import conversations

    orch, mentor = _Agent("onboarding"), _Agent("mentor")
    seq = [mentor, mentor]
    notes: list = []
    silent = [True, True]  # silent both times: one retry, never a loop

    async def background(_db, _agent):
        return True

    async def last(_db, _cid):
        return 10

    async def said_nothing(_db, _cid, _since):
        return silent.pop(0) if silent else False

    async def send(**kw):
        notes.append(kw.get("trailing_note"))
        return ""

    async def resolver(_db, _convo):
        return seq.pop(0)

    monkeypatch.setattr(conversations, "_reads_preamble_as_background", background)
    monkeypatch.setattr(conversations, "_last_sequence", last)
    monkeypatch.setattr(conversations, "_said_nothing", said_nothing)
    request = _request(SimpleNamespace(send=send), resolver)
    agent, _ = await _follow_handoffs(object(), request, SimpleNamespace(id=uuid.uuid4()), None, uuid.uuid4(), orch, "x")
    assert agent is mentor
    assert len(notes) == 2
    assert "Your previous attempt wrote nothing" in notes[1]


def test_the_note_is_stored_as_context_and_rides_last():
    """Stored as a context block (clients show none) and appended last: the
    next turn's history is the one this hop sent, so the prompt cache holds."""
    import inspect

    from luna_core.engine.chat import ChatRunner

    src = inspect.getsource(ChatRunner.send)
    assert "history.append" in src and "save_message" in src and '"type": "context"' in src


@pytest.mark.asyncio
async def test_routing_aware_resolver_receives_query_kwarg():
    # A resolver declaring (query, io) gets the turn's user text — the seam a
    # cold-start classifier hangs off. Legacy 2-arg resolvers (tests above)
    # keep working via signature inspection.
    orch = _Agent("orch")
    seen: dict = {"count": 0}

    async def resolver(_db, _convo, *, query=None, io=None):
        seen["count"] += 1
        seen["query"] = query
        seen["io"] = io
        return orch

    request = _request(_runner([]), resolver)
    convo = SimpleNamespace(id=uuid.uuid4())
    await _follow_handoffs(
        None, request, convo, None, uuid.uuid4(), orch, "x", query="user text"
    )
    assert seen["count"] == 1
    assert seen["query"] == "user text"
    assert seen["io"] is None  # no redis in this harness → no live channel


# --- optional RAG prompt augmentation -------------------------------------

def _req_with_provider(provider) -> SimpleNamespace:
    state = SimpleNamespace()
    if provider is not None:
        state.chat_context_provider = provider
    return SimpleNamespace(app=SimpleNamespace(state=state))


class _Ag:
    def __init__(self, instructions: str) -> None:
        self.instructions = instructions
        self.name = "doctor"


@pytest.mark.asyncio
async def test_augment_noop_without_provider():
    # No host hook → instructions are returned untouched (the feature is opt-in).
    request = _req_with_provider(None)
    out = await _augment_system_prompt(request, None, object(), _Ag("BASE"), "q")
    assert out == "BASE"


@pytest.mark.asyncio
async def test_augment_appends_provider_context():
    async def provider(_db, _conv, _agent, _query):
        return "PAST CASES"

    out = await _augment_system_prompt(
        _req_with_provider(provider), None, object(), _Ag("BASE"), "q"
    )
    assert out == f"BASE{SYSTEM_CONTEXT_SPLIT}PAST CASES"


@pytest.mark.asyncio
async def test_augment_skips_when_no_query_or_empty_context():
    async def provider(_db, _conv, _agent, _query):
        return None

    # empty query → provider not even consulted
    assert await _augment_system_prompt(
        _req_with_provider(provider), None, object(), _Ag("BASE"), ""
    ) == "BASE"
    # provider returns nothing → base unchanged
    assert await _augment_system_prompt(
        _req_with_provider(provider), None, object(), _Ag("BASE"), "q"
    ) == "BASE"


@pytest.mark.asyncio
async def test_augment_consults_provider_when_query_is_none():
    # A resumed turn (after an approval) and a handoff carry no new user
    # text, yet the host context still belongs in the prompt: the provider
    # is consulted with ``query=None`` and decides for itself.
    seen: list[object] = []

    async def provider(_db, _conv, _agent, query):
        seen.append(query)
        return "CTX"

    out = await _augment_system_prompt(
        _req_with_provider(provider), None, object(), _Ag("BASE"), None
    )
    assert out == f"BASE{SYSTEM_CONTEXT_SPLIT}CTX"
    assert seen == [None]


@pytest.mark.asyncio
async def test_augment_never_raises_on_provider_error():
    async def provider(_db, _conv, _agent, _query):
        raise RuntimeError("retrieval down")

    out = await _augment_system_prompt(
        _req_with_provider(provider), None, object(), _Ag("BASE"), "q"
    )
    assert out == "BASE"  # failures degrade to the base prompt


# --- the user's timezone in the call context --------------------------------

def _req_with_timezone_hook(hook) -> SimpleNamespace:
    state = SimpleNamespace()
    if hook is not None:
        state.user_timezone_provider = hook
    return SimpleNamespace(app=SimpleNamespace(state=state))


@pytest.mark.asyncio
async def test_call_context_carries_the_hosts_user_timezone():
    uid = uuid.uuid4()

    async def hook(_db, user_id):
        assert user_id == uid
        return "America/Bogota"

    ctx = await _call_context(_req_with_timezone_hook(hook), None, uid)
    assert ctx == {"user_id": str(uid), "timezone": "America/Bogota"}


@pytest.mark.asyncio
async def test_call_context_without_a_hook_or_on_error_is_just_the_user():
    uid = uuid.uuid4()

    async def broken(_db, _user_id):
        raise RuntimeError("profile down")

    assert await _call_context(_req_with_timezone_hook(None), None, uid) == {"user_id": str(uid)}
    assert await _call_context(_req_with_timezone_hook(broken), None, uid) == {"user_id": str(uid)}


@pytest.mark.asyncio
async def test_a_handoff_continuation_carries_the_timezone():
    orch, doc = _Agent("orch"), _Agent("doc")
    seq = [doc, doc]
    seen: list = []

    async def send(**kw):
        seen.append(kw["extra_call_context"])
        return "answer from doc"

    async def resolver(_db, _convo):
        return seq.pop(0)

    async def hook(_db, _user_id):
        return "America/Bogota"

    request = _request(SimpleNamespace(send=send), resolver)
    request.app.state.user_timezone_provider = hook
    await _follow_handoffs(None, request, SimpleNamespace(id=uuid.uuid4()), None, uuid.uuid4(), orch, "x")
    assert [c.get("timezone") for c in seen] == ["America/Bogota"]


class _Db:
    def __init__(self, agents: dict[str, _Agent]) -> None:
        self.agents = agents

    async def scalar(self, stmt):
        name = stmt.whereclause.right.value
        return self.agents.get(name)


@pytest.mark.asyncio
async def test_an_approved_call_resumes_with_the_agent_that_asked_for_it():
    mentor, onboarding = _Agent("mentor"), _Agent("onboarding")

    async def resolver(db, conversation):
        return onboarding  # the host routed the conversation elsewhere meanwhile

    db = _Db({"mentor": mentor, "onboarding": onboarding})
    assert await _resuming_agent(resolver, db, SimpleNamespace(), "mentor") is mentor


@pytest.mark.asyncio
async def test_the_resolver_picks_when_the_asking_agent_is_gone_or_unknown():
    onboarding = _Agent("onboarding")

    async def resolver(db, conversation):
        return onboarding

    db = _Db({"onboarding": onboarding})
    assert await _resuming_agent(resolver, db, SimpleNamespace(), "retired") is onboarding
    assert await _resuming_agent(resolver, db, SimpleNamespace(), None) is onboarding


@pytest.mark.asyncio
async def test_the_agent_handed_the_turn_reads_its_own_turn_context(monkeypatch):
    """The user's message carries the context built for the agent that took
    it; the doctor handed the turn reads its own (its case, the grow's moving
    state) in the hop's last message, before the note — never stored."""
    from luna_core.routers import conversations

    orch, doctor = _Agent("orchestrator"), _Agent("doctor")
    seq = [doctor, doctor]
    notes: list = []
    asked: list = []

    async def background(_db, _agent):
        return True

    async def last(_db, _cid):
        return 10

    async def silent(_db, _cid, _since):
        return False

    async def turn_context(_db, _conversation, agent, *, query=None):
        asked.append((agent.name, query))
        return f"[CASO] for {agent.name}"

    async def send(**kw):
        notes.append(kw.get("trailing_note"))
        return "answer"

    async def resolver(_db, _convo):
        return seq.pop(0)

    monkeypatch.setattr(conversations, "_reads_preamble_as_background", background)
    monkeypatch.setattr(conversations, "_last_sequence", last)
    monkeypatch.setattr(conversations, "_said_nothing", silent)
    request = _request(SimpleNamespace(send=send), resolver)
    request.app.state.chat_turn_context_provider = turn_context
    await _follow_handoffs(object(), request, SimpleNamespace(id=uuid.uuid4()), None, uuid.uuid4(), orch, "x",
                           query="¿qué tiene mi planta?")
    assert asked == [("doctor", "¿qué tiene mi planta?")]
    assert notes[0].startswith("[CASO] for doctor\n\n[HANDOFF]")
    assert "[From the app, not from the grower]" in notes[0]


@pytest.mark.asyncio
async def test_a_model_that_reads_the_note_keeps_its_system_prompt(monkeypatch):
    """The preamble in the system prompt changed it for the hop alone: the next
    turn's prompt differed before the whole history, which was cached again."""
    from luna_core.routers import conversations

    orch, doctor = _Agent("orchestrator"), _Agent("doctor")
    seq = [doctor, doctor]
    prompts: list = []

    async def background(_db, _agent):
        return True

    async def last(_db, _cid):
        return 10

    async def silent(_db, _cid, _since):
        return False

    async def send(**kw):
        prompts.append(kw["system_prompt"])
        return "answer"

    async def resolver(_db, _convo):
        return seq.pop(0)

    monkeypatch.setattr(conversations, "_reads_preamble_as_background", background)
    monkeypatch.setattr(conversations, "_last_sequence", last)
    monkeypatch.setattr(conversations, "_said_nothing", silent)
    request = _request(SimpleNamespace(send=send), resolver)
    await _follow_handoffs(object(), request, SimpleNamespace(id=uuid.uuid4()), None, uuid.uuid4(), orch, "x")
    assert prompts == ["x"]
