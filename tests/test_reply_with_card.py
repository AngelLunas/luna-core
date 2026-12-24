"""A card reaches the user with the reply. A line on what the model was about
to look at, written before its reads, is not that reply: the words are asked
for when the card comes, and only the model can say they were already given."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine import agent as engine
from luna_core.engine.agent import _AFTER_EARLIER_WORDS, AgentRunner, SuspendedForApproval
from luna_core.llm.base import ToolDefinition
from luna_core.mcp.system_tools.registry import SystemTool

from .test_words_beside_call import CUE, _ask, _Emitter, _ScriptedLLM

LINE = {"type": "text", "text": "Voy a revisar las fotos junto con el historial de Huerta."}
REPLY = {"type": "text", "text": "La flor de la tercera foto tiene un parche café; ábrela hoy."}


def _use(name: str, call_id: str, **args) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


async def _run(monkeypatch, replies, *, fails: bool = False):
    async def look(args, *, call_context):
        return {"error": "no pude leer"} if fails else {"analysis": "parche café"}

    async def shown(args, *, call_context):
        return {"shown": True}

    schema = {"type": "object"}
    tools = {
        "look": SystemTool(name="look", description="", input_schema=schema, handler=look, scope="catalog"),
        "remind": SystemTool(name="remind", description="", input_schema=schema, handler=shown, scope="catalog"),
        "ask_choice": SystemTool(name="ask_choice", description="", input_schema=schema, handler=shown,
                                 scope="catalog", terminal=True, words_cue=CUE),
    }
    llm, emitter = _ScriptedLLM(replies), _Emitter()
    runner = AgentRunner(llm_router=llm, mcp_client=SimpleNamespace())

    async def resolve_tools(db, agent_id, context_tool_names):
        return [ToolDefinition(name=n, input_schema=schema) for n in tools], tools

    async def approval_names(db, agent_id):
        return {"remind"}

    async def no_rows(*_a, **_k):
        return []

    monkeypatch.setattr(runner, "_resolve_tools", resolve_tools)
    monkeypatch.setattr(runner, "_approval_required_names", approval_names)
    monkeypatch.setattr(engine, "create_pending_approvals", no_rows)
    agent = SimpleNamespace(
        id=uuid.uuid4(), name="savia-doctor", llm_provider_id=None, temperature=0.2,
        model="m", reasoning_effort=None, output_schema=None, builtin_tools=None,
    )
    result = await runner.run(
        agent=agent, history=[], new_message="[fotos]", scope_id=uuid.uuid4(), node_id="chat",
        emitter=emitter, db=None, redis=None, system_prompt="s", approval_enabled=True,
    )
    return result, llm, emitter


def _cue(call: dict) -> str:
    return call["messages"][-1]["content"][-1]["text"]


@pytest.mark.asyncio
async def test_a_card_after_a_line_before_the_reads_still_gets_its_reply(monkeypatch):
    result, llm, emitter = await _run(monkeypatch, [
        [LINE, _use("look", "l1")], [_use("remind", "r1")], [REPLY],
    ])
    assert isinstance(result, SuspendedForApproval)
    assert emitter.added == [REPLY["text"]]
    assert _AFTER_EARLIER_WORDS in _cue(llm.calls[-1])


@pytest.mark.asyncio
async def test_so_does_a_question_the_user_sees(monkeypatch):
    _, _, emitter = await _run(monkeypatch, [[LINE, _use("look", "l1")], [_ask()], [REPLY]])
    assert emitter.added == [REPLY["text"]]


@pytest.mark.asyncio
async def test_a_reply_beside_a_call_that_failed_is_not_asked_for_twice(monkeypatch):
    _, llm, emitter = await _run(monkeypatch, [
        [REPLY, _use("look", "l1")], [_use("remind", "r1")],
    ], fails=True)
    assert emitter.added == [] and len(llm.calls) == 2


@pytest.mark.asyncio
async def test_a_card_with_its_reply_costs_no_extra_request(monkeypatch):
    _, llm, emitter = await _run(monkeypatch, [
        [LINE, _use("look", "l1")], [REPLY, _use("remind", "r1")],
    ])
    assert emitter.added == [] and len(llm.calls) == 2


@pytest.mark.asyncio
async def test_a_card_with_nothing_said_before_is_asked_as_always(monkeypatch):
    _, llm, _ = await _run(monkeypatch, [[_use("remind", "r1")], [REPLY]])
    assert _AFTER_EARLIER_WORDS not in _cue(llm.calls[-1])
