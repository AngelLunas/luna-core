"""A tool may fill in its input from what the call names (``expand_input``):

- before a gated call is put to the user, so the approval holds the whole
  input and a problem in it goes back to the model instead;
- on resume, the stored call is expanded the same way, so an approved call is
  not mistaken for one the user edited;
- a gated call that builds on other calls of its own turn goes alone, after
  them: those only run once it is decided.
"""
from __future__ import annotations

import dataclasses
import json
import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine import agent as agent_mod
from luna_core.engine.agent import AgentRunner, SuspendedForApproval
from luna_core.llm.base import ToolDefinition
from luna_core.mcp.system_tools.registry import SystemTool
from luna_core.models.tool_approval import ToolApproval, ToolApprovalStatus

SCHEMA = {
    "type": "object",
    "properties": {"crop": {"type": "string"}, "from_draft": {"type": "boolean"}, "phases": {"type": "array"}},
    "required": ["crop"],
}
DRAFT = [{"name": "Vegetativo", "entries": [{"title": "Regar"}]}]


class _Emitter:
    def __init__(self) -> None:
        self.events: list = []

    async def emit(self, event_type, node_id=None, payload=None):
        self.events.append((event_type, payload))
        return SimpleNamespace(sequence=1)

    async def save_message(self, node_id=None, role=None, content=None):
        pass

    def for_session(self, db):
        return self


class _ScriptedLLM:
    def __init__(self, replies: list[list[dict]]) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def complete(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


async def _expand(args, call_context):
    args = dict(args)
    if args.pop("from_draft", False):
        if not DRAFT:
            raise ValueError("no phase has been written yet")
        args["phases"] = DRAFT
    return args


def _plan_tool(seen: list) -> SystemTool:
    async def handler(args, *, call_context):
        seen.append(args)
        return {"saved": True}

    return SystemTool(
        name="create_crop_plan", description="", input_schema=SCHEMA,
        handler=handler, scope="catalog", expand_input=_expand,
    )


def _call(call_id: str, name: str = "create_crop_plan", **input_) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": {"crop": "Huerto", **input_}}


async def _run(monkeypatch, llm: _ScriptedLLM, ran: list):
    created: list = []

    async def fake_create(db, *, conversation_id, tool_uses, agent_name=None, **_kw):
        rows = [
            ToolApproval(tool_use_id=tu["id"], tool_name=tu["name"], tool_input=tu["input"],
                         status=ToolApprovalStatus.pending.value)
            for tu in tool_uses
        ]
        created.extend(rows)
        return rows

    async def write_phase(args, *, call_context):
        ran.append(args)
        return {"saved": args.get("phase")}

    phase_tool = SystemTool(
        name="write_plan_phase", description="", input_schema={"type": "object"},
        handler=write_phase, scope="catalog",
    )
    runner = AgentRunner(llm_router=llm, mcp_client=SimpleNamespace())

    async def resolve_tools(db, agent_id, context_tool_names):
        return (
            [ToolDefinition(name="create_crop_plan", input_schema=SCHEMA),
             ToolDefinition(name="write_plan_phase", input_schema={"type": "object"})],
            {"create_crop_plan": _plan_tool([]), "write_plan_phase": phase_tool},
        )

    async def approval_names(db, agent_id):
        return {"create_crop_plan"}

    monkeypatch.setattr(runner, "_resolve_tools", resolve_tools)
    monkeypatch.setattr(runner, "_approval_required_names", approval_names)
    monkeypatch.setattr(agent_mod, "create_pending_approvals", fake_create)
    agent = SimpleNamespace(
        id=uuid.uuid4(), name="savia-planner", llm_provider_id=None, temperature=0.2,
        model="m", reasoning_effort=None, output_schema=None, builtin_tools=None,
    )
    result = await runner.run(
        agent=agent, history=[], new_message="Escribe el plan", scope_id=uuid.uuid4(),
        node_id="chat", emitter=_Emitter(), db=None, redis=None, system_prompt="s",
        approval_enabled=True,
    )
    return result, created


@pytest.mark.asyncio
async def test_the_approval_holds_the_expanded_input(monkeypatch):
    llm = _ScriptedLLM([[{"type": "text", "text": "Te dejo el plan."}, _call("p1", from_draft=True)]])
    result, created = await _run(monkeypatch, llm, [])
    assert isinstance(result, SuspendedForApproval)
    assert created[0].tool_input == {"crop": "Huerto", "phases": DRAFT}


@pytest.mark.asyncio
async def test_a_problem_in_the_expansion_goes_back_to_the_model(monkeypatch):
    DRAFT.clear()
    try:
        llm = _ScriptedLLM([
            [{"type": "text", "text": "Te dejo el plan."}, _call("p1", from_draft=True)],
            [{"type": "text", "text": "Lo escribo."}, _call("p2", phases=[{"name": "Flor"}])],
        ])
        result, created = await _run(monkeypatch, llm, [])
        assert [a.tool_use_id for a in created] == ["p2"]
        answer = next(b for m in llm.calls[1]["messages"] if m["role"] == "user"
                      for b in m["content"] if b.get("type") == "tool_result")
        assert answer["is_error"] is True and "no phase has been written yet" in answer["content"]
    finally:
        DRAFT.append({"name": "Vegetativo", "entries": [{"title": "Regar"}]})


@pytest.mark.asyncio
async def test_a_call_that_builds_on_its_own_turn_goes_alone_after_it(monkeypatch):
    ran: list = []
    llm = _ScriptedLLM([
        [{"type": "text", "text": "Escribo."}, _call("w1", "write_plan_phase", phase="veg"), _call("p1", from_draft=True)],
        [{"type": "text", "text": "Te dejo el plan."}, _call("p2", from_draft=True)],
    ])
    result, created = await _run(monkeypatch, llm, ran)
    assert ran == [{"crop": "Huerto", "phase": "veg"}]  # the phase ran in the refused turn
    assert [a.tool_use_id for a in created] == ["p2"]  # the plan went alone, after it
    answers = {b["tool_use_id"]: b for m in llm.calls[1]["messages"] if m["role"] == "user"
               for b in m["content"] if b.get("type") == "tool_result"}
    assert "send this call alone" in answers["p1"]["content"]


@pytest.mark.asyncio
async def test_an_approved_expanded_call_is_not_taken_for_an_edit():
    seen: list = []
    approval = ToolApproval(
        tool_use_id="p1", tool_name="create_crop_plan", status=ToolApprovalStatus.approved.value,
        tool_input={"crop": "Huerto", "phases": DRAFT},  # as expanded before approval
    )
    blocks, _t, _v = await AgentRunner(llm_router=SimpleNamespace(), mcp_client=SimpleNamespace())._execute_tool_uses(
        [_call("p1", from_draft=True)],  # as the stored message holds it
        decisions={"p1": approval},
        system_by_name={"create_crop_plan": _plan_tool(seen)},
        call_context={},
        emitter=_Emitter(),
        node_id="chat",
    )
    assert seen == [{"crop": "Huerto", "phases": DRAFT}]
    assert "edited_by_user" not in json.loads(blocks[0]["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [ToolApprovalStatus.approved.value, None])
async def test_an_approved_call_runs_as_seen_when_its_expansion_no_longer_passes(status):
    seen: list = []
    approval = ToolApproval(
        tool_use_id="p1", tool_name="create_crop_plan", status=status,
        tool_input={"crop": "Huerto", "phases": [{"name": "Vegetativo"}]},
    ) if status else None
    tool = _plan_tool(seen)

    async def refuses(args, call_context):
        raise ValueError("a rule written since")

    tool = dataclasses.replace(tool, expand_input=refuses)
    [block], _t, _v = await AgentRunner(llm_router=SimpleNamespace(), mcp_client=SimpleNamespace())._execute_tool_uses(
        [_call("p1", from_draft=True)], decisions={"p1": approval} if approval else {},
        system_by_name={"create_crop_plan": tool}, call_context={}, emitter=_Emitter(), node_id="chat",
    )
    if approval:
        assert seen == [{"crop": "Huerto", "phases": [{"name": "Vegetativo"}]}]
        assert not block.get("is_error") and "edited_by_user" not in json.loads(block["content"])
    else:
        assert seen == [] and block["is_error"] and "a rule written since" in block["content"]
