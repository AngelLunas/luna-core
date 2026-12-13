"""A turn never ends with a call that failed and was not sent again: the
model is put back to it once, with what failed, and the turn then ends the
way it was ending — the question already on screen is not asked twice."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine.agent import AgentRunner
from luna_core.llm.base import ToolDefinition
from luna_core.mcp.system_tools.registry import SystemTool


class _Emitter:
    def __init__(self) -> None:
        self.saved: list = []

    async def emit(self, event_type, node_id=None, payload=None):
        return SimpleNamespace(sequence=1)

    async def save_message(self, node_id=None, role=None, content=None):
        self.saved.append((role, content))

    async def add_text_to_last_assistant(self, text: str, phase=None):
        pass

    def live_only(self):
        return SimpleNamespace(for_session=lambda db: None)

    def for_session(self, db):
        return self


class _ScriptedLLM:
    def __init__(self, replies: list[list[dict]]) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def complete(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def _use(call_id: str, name: str, **input_) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": input_}


async def _run(monkeypatch, llm: _ScriptedLLM, emitter: _Emitter):
    ran: list = []

    async def set_intent(args, *, call_context):
        ran.append(("set_intent", args))
        if "medium" in args:
            return {"error": "la maceta es de las plantas: vuelve a llamar sin `medium`"}
        return {"saved": True}

    async def ask_choice(args, *, call_context):
        ran.append(("ask_choice", args))
        return {"shown": True}

    tools = {
        "set_intent": SystemTool(name="set_intent", description="", input_schema={"type": "object"},
                                 handler=set_intent, scope="catalog"),
        "ask_choice": SystemTool(name="ask_choice", description="", input_schema={"type": "object"},
                                 handler=ask_choice, scope="catalog", terminal=True),
    }
    runner = AgentRunner(llm_router=llm, mcp_client=SimpleNamespace())

    async def resolve_tools(db, agent_id, context_tool_names):
        return [ToolDefinition(name=n, input_schema={"type": "object"}) for n in tools], tools

    async def approval_names(db, agent_id):
        return set()

    monkeypatch.setattr(runner, "_resolve_tools", resolve_tools)
    monkeypatch.setattr(runner, "_approval_required_names", approval_names)
    agent = SimpleNamespace(
        id=uuid.uuid4(), name="savia-mentor", llm_provider_id=None, temperature=0.2,
        model="m", reasoning_effort=None, output_schema=None, builtin_tools=None,
    )
    result = await runner.run(
        agent=agent, history=[], new_message="hazme el plan", scope_id=uuid.uuid4(),
        node_id="chat", emitter=emitter, db=None, redis=None, system_prompt="s",
        approval_enabled=True,
    )
    return result, ran


def _cue_in(message: dict) -> str:
    return " ".join(b.get("context", "") for b in message["content"] if b.get("type") == "context")


@pytest.mark.asyncio
async def test_a_failed_call_left_behind_a_question_is_sent_again_and_the_question_stands(monkeypatch):
    llm = _ScriptedLLM([
        [_use("i1", "set_intent", medium="coco", feeding_source="water")],
        [{"type": "text", "text": "¿Pones luz de apoyo?"}, _use("q1", "ask_choice", field="light")],
        [_use("i2", "set_intent", feeding_source="water")],
    ])
    emitter = _Emitter()
    result, ran = await _run(monkeypatch, llm, emitter)

    assert ran == [
        ("set_intent", {"medium": "coco", "feeding_source": "water"}),
        ("ask_choice", {"field": "light"}),
        ("set_intent", {"feeding_source": "water"}),
    ]
    assert result == {"field": "light"}  # ends as it was ending: on the question
    assert len(llm.calls) == 3  # nothing after the resend: the question is not asked again
    cue = _cue_in(llm.calls[2]["messages"][-1])
    assert "set_intent" in cue and "sin `medium`" in cue
    # The cue is kept with the results it answered, never shown as theirs.
    assert any(b.get("type") == "context" for _role, content in emitter.saved for b in content)


@pytest.mark.asyncio
async def test_a_failed_call_left_behind_a_last_message_is_sent_again(monkeypatch):
    llm = _ScriptedLLM([
        [_use("i1", "set_intent", medium="coco", feeding_source="water")],
        [{"type": "text", "text": "Listo, tu plan va en coco."}],
        [_use("i2", "set_intent", feeding_source="water")],
    ])
    emitter = _Emitter()
    _, ran = await _run(monkeypatch, llm, emitter)
    assert ran[-1] == ("set_intent", {"feeding_source": "water"})
    assert len(llm.calls) == 3
    # The cue goes as a message of its own after the last words: a user turn
    # with only a context block, which the app never draws.
    alone = [m for m in llm.calls[2]["messages"] if m["role"] == "user" and _cue_in(m)]
    assert len(alone) == 1 and all(b["type"] == "context" for b in alone[0]["content"])
    assert "set_intent" in _cue_in(alone[0])


@pytest.mark.asyncio
async def test_a_call_fixed_in_the_turn_is_not_put_back(monkeypatch):
    llm = _ScriptedLLM([
        [_use("i1", "set_intent", medium="coco", feeding_source="water")],
        [_use("i2", "set_intent", feeding_source="water")],
        [{"type": "text", "text": "¿Pones luz?"}, _use("q1", "ask_choice", field="light")],
    ])
    _, ran = await _run(monkeypatch, llm, _Emitter())
    assert len(llm.calls) == 3 and ran[-1][0] == "ask_choice"


@pytest.mark.asyncio
async def test_it_is_put_back_once_and_the_turn_ends_even_if_it_fails_again(monkeypatch):
    llm = _ScriptedLLM([
        [_use("i1", "set_intent", medium="coco")],
        [{"type": "text", "text": "¿Pones luz?"}, _use("q1", "ask_choice", field="light")],
        [_use("i2", "set_intent", medium="coco")],
    ])
    result, ran = await _run(monkeypatch, llm, _Emitter())
    assert len(llm.calls) == 3 and result == {"field": "light"}


@pytest.mark.asyncio
async def test_a_model_that_sends_nothing_back_ends_the_turn_as_it_was(monkeypatch):
    llm = _ScriptedLLM([
        [_use("i1", "set_intent", medium="coco")],
        [{"type": "text", "text": "¿Pones luz?"}, _use("q1", "ask_choice", field="light")],
        [],
    ])
    result, _ = await _run(monkeypatch, llm, _Emitter())
    assert len(llm.calls) == 3 and result == {"field": "light"}


@pytest.mark.asyncio
async def test_words_the_model_writes_on_the_resend_never_reach_the_user(monkeypatch):
    """Told to send the call again with no words, Haiku wrote «Todo lo que me
    dijiste ya está guardado…» as well (2026-12-13): the resend is read whole
    and only its calls are kept."""
    llm = _ScriptedLLM([
        [_use("i1", "set_intent", medium="coco", feeding_source="water")],
        [{"type": "text", "text": "¿Pones luz?"}, _use("q1", "ask_choice", field="light")],
        [{"type": "text", "text": "Todo lo que me dijiste ya está guardado."}, _use("i2", "set_intent", feeding_source="water")],
    ])
    emitter = _Emitter()
    result, ran = await _run(monkeypatch, llm, emitter)
    assert ran[-1] == ("set_intent", {"feeding_source": "water"}) and result == {"field": "light"}
    saved_texts = [b.get("text") for _role, content in emitter.saved for b in content if b.get("type") == "text"]
    assert "Todo lo que me dijiste ya está guardado." not in saved_texts


@pytest.mark.asyncio
async def test_a_resend_with_only_words_keeps_nothing(monkeypatch):
    llm = _ScriptedLLM([
        [_use("i1", "set_intent", medium="coco")],
        [{"type": "text", "text": "¿Pones luz?"}, _use("q1", "ask_choice", field="light")],
        [{"type": "text", "text": "No se puede arreglar."}],
    ])
    emitter = _Emitter()
    result, ran = await _run(monkeypatch, llm, emitter)
    assert result == {"field": "light"} and len(ran) == 2
    assert not any(b.get("type") == "context" for _role, content in emitter.saved for b in content)
    assert all(b.get("text") != "No se puede arreglar." for _role, content in emitter.saved for b in content)
