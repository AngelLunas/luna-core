"""A message that already says something and only keeps the books — every
call in it ``quiet`` — ends the turn once those calls ran: the next pass of
the model wrote the same message again (eight new accounts of Savia saw it
twice on 2026-12-01). A quiet call that fails, a call that is not quiet, or
quiet calls with no words, go on as before.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine.agent import AgentRunner
from luna_core.llm.base import ToolDefinition
from luna_core.mcp.system_tools.registry import SystemTool

ANSWER = "Creé las seis plantas en el Invernadero. Ahora cómo las trabajas: ¿cada cuánto riegas?"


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


def _call(name: str, call_id: str) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": {"step": "plants"}}


async def _run(monkeypatch, llm: _ScriptedLLM, *, step_fails: bool = False):
    ran: list[str] = []

    async def set_step(args, *, call_context):
        ran.append("set_onboarding_step")
        return {"error": "el paso no existe"} if step_fails else {"status": "done"}

    async def create_plant(args, *, call_context):
        ran.append("create_plant")
        return {"created": 6}

    tools = {
        "set_onboarding_step": SystemTool(
            name="set_onboarding_step", description="", input_schema={"type": "object"},
            handler=set_step, scope="catalog", quiet=True,
        ),
        "create_plant": SystemTool(
            name="create_plant", description="", input_schema={"type": "object"},
            handler=create_plant, scope="catalog",
        ),
    }
    runner = AgentRunner(llm_router=llm, mcp_client=SimpleNamespace())

    async def resolve_tools(db, agent_id, context_tool_names):
        return [ToolDefinition(name=n, input_schema={"type": "object"}) for n in tools], tools

    async def approval_names(db, agent_id):
        return set()

    monkeypatch.setattr(runner, "_resolve_tools", resolve_tools)
    monkeypatch.setattr(runner, "_approval_required_names", approval_names)
    agent = SimpleNamespace(
        id=uuid.uuid4(), name="savia-onboarding", llm_provider_id=None, temperature=0.2,
        model="m", reasoning_effort=None, output_schema=None, builtin_tools=None,
    )
    result = await runner.run(
        agent=agent, history=[], new_message="Son seis", scope_id=uuid.uuid4(),
        node_id="chat", emitter=_Emitter(), db=None, redis=None, system_prompt="s",
    )
    return result, ran


@pytest.mark.asyncio
async def test_words_and_a_quiet_call_end_the_turn_without_saying_it_twice(monkeypatch):
    llm = _ScriptedLLM([[{"type": "text", "text": ANSWER}, _call("set_onboarding_step", "s1")]])
    result, ran = await _run(monkeypatch, llm)
    assert ran == ["set_onboarding_step"]
    assert result == ANSWER
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_a_call_that_is_not_quiet_still_gets_its_answer_read(monkeypatch):
    llm = _ScriptedLLM([
        [{"type": "text", "text": "Las creo."}, _call("create_plant", "c1"), _call("set_onboarding_step", "s1")],
        [{"type": "text", "text": ANSWER}],
    ])
    result, ran = await _run(monkeypatch, llm)
    assert ran == ["create_plant", "set_onboarding_step"] and result == ANSWER
    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_a_quiet_call_that_fails_goes_back_to_the_model(monkeypatch):
    llm = _ScriptedLLM([
        [{"type": "text", "text": ANSWER}, _call("set_onboarding_step", "s1")],
        [{"type": "text", "text": "(corregido)"}],
        # Its words did not send the call again: it is put back once, and the
        # turn ends on those words.
        [_call("set_onboarding_step", "s2")],
    ])
    result, ran = await _run(monkeypatch, llm, step_fails=True)
    assert len(llm.calls) == 3 and result == "(corregido)"
    assert ran == ["set_onboarding_step", "set_onboarding_step"]


@pytest.mark.asyncio
async def test_a_quiet_call_with_no_words_lets_the_model_speak(monkeypatch):
    llm = _ScriptedLLM([[_call("set_onboarding_step", "s1")], [{"type": "text", "text": ANSWER}]])
    result, _ = await _run(monkeypatch, llm)
    assert len(llm.calls) == 2 and result == ANSWER


@pytest.mark.asyncio
async def test_words_marked_commentary_go_on_after_a_quiet_call(monkeypatch):
    """«Reescribo el plan» marked commentary, then a quiet call: the model said
    it goes on, so it gets its next pass — where it starts the plan."""
    llm = _ScriptedLLM([
        [{"type": "text", "text": "Reescribo el plan.", "phase": "commentary"}, _call("set_onboarding_step", "s1")],
        [{"type": "text", "text": ANSWER, "phase": "final_answer"}],
    ])
    result, ran = await _run(monkeypatch, llm)
    assert ran == ["set_onboarding_step"]
    assert len(llm.calls) == 2 and ANSWER in result
