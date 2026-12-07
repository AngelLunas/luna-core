"""Human-in-the-loop tool approval — decision semantics.

Covers the decision logic without a DB, mirroring the fake-driven style of the
other engine tests:
  - ``_should_reinvoke``: re-call the LLM unless the whole turn was rejected with
    no reasons.
  - ``_execute_tool_uses`` with decisions: a rejected tool_use produces a
    rejection tool_result and does NOT run the handler; an approved (or
    never-gated) one runs it.
  - ``should_cascade_rejection``: a correction rejects the turn's other gated
    calls too; a plain discard does not.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from luna_core.engine.agent import AgentRunner, _should_reinvoke
from luna_core.mcp.system_tools.registry import SystemTool
from luna_core.models.tool_approval import ToolApproval, ToolApprovalStatus
from luna_core.services.tool_approval import should_cascade_rejection


def _tool_use(tid: str, name: str = "log_care_event", inp: dict | None = None) -> dict:
    return {"type": "tool_use", "id": tid, "name": name, "input": inp or {}}


def _approval(tid: str, status: ToolApprovalStatus, reason: str | None = None):
    return ToolApproval(
        tool_use_id=tid,
        tool_name="log_care_event",
        status=status.value,
        reason=reason,
    )


class _FakeEmitter:
    def __init__(self) -> None:
        self.events: list = []

    async def emit(self, event_type, node_id=None, payload=None):
        self.events.append((event_type, payload))
        return SimpleNamespace(sequence=1)


def test_should_reinvoke_cases():
    a, b = _tool_use("a"), _tool_use("b")
    # approve → re-invoke
    assert _should_reinvoke([a], {"a": _approval("a", ToolApprovalStatus.approved)})
    # reject plain → do NOT re-invoke
    assert not _should_reinvoke(
        [a], {"a": _approval("a", ToolApprovalStatus.rejected)}
    )
    # reject WITH reason → re-invoke (LLM must acknowledge)
    assert _should_reinvoke(
        [a], {"a": _approval("a", ToolApprovalStatus.rejected, reason="do X")}
    )
    # mixed (one approved, one rejected-plain) → re-invoke
    assert _should_reinvoke(
        [a, b],
        {
            "a": _approval("a", ToolApprovalStatus.approved),
            "b": _approval("b", ToolApprovalStatus.rejected),
        },
    )
    # never-gated auto tool (no decision) counts as executed → re-invoke
    assert _should_reinvoke([a], {})


def _runner() -> AgentRunner:
    return AgentRunner(llm_router=SimpleNamespace(), mcp_client=SimpleNamespace())


def _tool(handler) -> SystemTool:
    return SystemTool(
        name="log_care_event",
        description="",
        input_schema={},
        handler=handler,
        scope="catalog",
        terminal=False,
    )


@pytest.mark.asyncio
async def test_rejected_tool_use_skips_handler():
    called: list = []

    async def handler(args, *, call_context):
        called.append(args)
        return {"ok": True}

    blocks, terminal, _tv = await _runner()._execute_tool_uses(
        [_tool_use("a")],
        decisions={"a": _approval("a", ToolApprovalStatus.rejected, reason="no")},
        system_by_name={"log_care_event": _tool(handler)},
        call_context={},
        emitter=_FakeEmitter(),
        node_id="chat",
    )

    assert called == []  # handler never ran
    assert terminal is False
    assert blocks[0]["type"] == "tool_result"
    assert blocks[0]["tool_use_id"] == "a"
    assert blocks[0]["is_error"] is True
    assert "did not approve" in blocks[0]["content"]
    assert "no" in blocks[0]["content"]  # the reason is surfaced to the LLM


@pytest.mark.asyncio
async def test_approved_tool_use_runs_handler():
    called: list = []

    async def handler(args, *, call_context):
        called.append(args)
        return {"saved": True}

    blocks, _terminal, _tv = await _runner()._execute_tool_uses(
        [_tool_use("a", inp={"x": 1})],
        decisions={"a": _approval("a", ToolApprovalStatus.approved)},
        system_by_name={"log_care_event": _tool(handler)},
        call_context={},
        emitter=_FakeEmitter(),
        node_id="chat",
    )

    assert called == [{"x": 1}]  # handler ran with the tool input
    assert blocks[0]["type"] == "tool_result"
    assert blocks[0]["tool_use_id"] == "a"
    assert "is_error" not in blocks[0]


def test_should_cascade_rejection_cases():
    rejected = ToolApprovalStatus.rejected.value
    approved = ToolApprovalStatus.approved.value
    # a correction applies to the whole plan → take the siblings down with it
    assert should_cascade_rejection(rejected, "the light runs 6pm-12")
    # a plain discard is per-call → siblings stay for the user to decide
    assert not should_cascade_rejection(rejected, None)
    assert not should_cascade_rejection(rejected, "   ")
    # approving never cascades, reason or not
    assert not should_cascade_rejection(approved, "looks good")


# --- words beside an approval ------------------------------------------------


class _WordsLLM:
    def __init__(self, reply: list[dict]) -> None:
        self.reply = reply
        self.asked: list = []

    async def complete(self, **kwargs):
        self.asked.append(kwargs["messages"])
        return self.reply


class _ConversationEmitter(_FakeEmitter):
    def __init__(self) -> None:
        super().__init__()
        self.added: list[str] = []

    async def add_text_to_last_assistant(self, text: str, phase=None):
        self.added.append(text)

    def live_only(self):
        return SimpleNamespace(for_session=lambda db: None)


def _agent():
    return SimpleNamespace(name="a", llm_provider_id=None, temperature=0.2, model="m", reasoning_effort=None)


async def _words(llm, emitter):
    runner = AgentRunner(llm_router=llm, mcp_client=SimpleNamespace())
    await runner._words_beside(
        result="Not run yet: awaiting the user's approval.", cue="cue", agent=_agent(), messages=[{"role": "assistant", "content": [_tool_use("a")]}],
        tool_uses=[_tool_use("a")], system="s", tools=[], scope_id=None, node_id="chat",
        emitter=emitter, timezone=None,
    )


@pytest.mark.asyncio
async def test_a_silent_pause_gets_the_words_the_user_reads():
    llm = _WordsLLM([{"type": "text", "text": "Encontré esto; recomiendo aquello."}])
    emitter = _ConversationEmitter()
    await _words(llm, emitter)
    assert emitter.added == ["Encontré esto; recomiendo aquello."]
    # the pending call is answered as not run, so the request stays well-formed
    last = llm.asked[0][-1]["content"]
    assert last[0]["type"] == "tool_result" and last[0]["tool_use_id"] == "a"
    assert "not run" in last[0]["content"].lower()


@pytest.mark.asyncio
async def test_no_conversation_no_extra_call():
    llm = _WordsLLM([{"type": "text", "text": "x"}])
    await _words(llm, _FakeEmitter())  # a scope that cannot hold words
    assert llm.asked == []


@pytest.mark.asyncio
async def test_a_reply_without_text_adds_nothing():
    llm = _WordsLLM([{"type": "tool_use", "id": "b", "name": "x", "input": {}}])
    emitter = _ConversationEmitter()
    await _words(llm, emitter)
    assert emitter.added == []


@pytest.mark.asyncio
async def test_approved_with_corrected_inputs_runs_them_and_says_so():
    called: list = []

    async def handler(args, *, call_context):
        called.append(args)
        return {"summary": "Cosecha", "saved": True}

    approval = _approval("a", ToolApprovalStatus.approved)
    approval.tool_input = {"x": 2}
    blocks, _terminal, _tv = await _runner()._execute_tool_uses(
        [_tool_use("a", inp={"x": 1})],
        decisions={"a": approval},
        system_by_name={"log_care_event": _tool(handler)},
        call_context={},
        emitter=_FakeEmitter(),
        node_id="chat",
    )

    assert called == [{"x": 2}]  # what the user corrected ran, not the proposal
    content = json.loads(blocks[0]["content"])
    assert list(content)[:2] == ["summary", "saved"]  # the head a client reads stays first
    assert content["edited_by_user"]["ran_with"] == {"x": 2}
    assert "their decision" in content["edited_by_user"]["note"]


@pytest.mark.asyncio
async def test_approved_with_the_same_inputs_is_a_plain_approval():
    async def handler(args, *, call_context):
        return {"saved": True}

    approval = _approval("a", ToolApprovalStatus.approved)
    approval.tool_input = {"x": 1}
    blocks, _terminal, _tv = await _runner()._execute_tool_uses(
        [_tool_use("a", inp={"x": 1})],
        decisions={"a": approval},
        system_by_name={"log_care_event": _tool(handler)},
        call_context={},
        emitter=_FakeEmitter(),
        node_id="chat",
    )
    content = json.loads(blocks[0]["content"])
    assert "edited_by_user" not in content
    # …and says the user approved it, so no agent takes it for its own write.
    assert content["saved"] is True
    assert "approved this call" in content["approved_by_user"]


@pytest.mark.asyncio
async def test_a_call_never_gated_carries_no_approval():
    async def handler(args, *, call_context):
        return {"saved": True}

    blocks, _terminal, _tv = await _runner()._execute_tool_uses(
        [_tool_use("a", inp={"x": 1})],
        decisions=None,
        system_by_name={"log_care_event": _tool(handler)},
        call_context={},
        emitter=_FakeEmitter(),
        node_id="chat",
    )
    assert "approved_by_user" not in json.loads(blocks[0]["content"])


def test_corrected_inputs_go_with_an_approval_only():
    from pydantic import ValidationError

    from luna_core.schemas.tool_approval import ToolApprovalDecision

    assert ToolApprovalDecision(decision="approved", tool_input={"x": 2}).tool_input == {"x": 2}
    with pytest.raises(ValidationError):
        ToolApprovalDecision(decision="rejected", tool_input={"x": 2})


def test_bulk_approve_takes_the_ids_once_and_never_none():
    from uuid import uuid4

    from pydantic import ValidationError

    from luna_core.schemas.tool_approval import ToolApprovalBulkApprove

    a, b = uuid4(), uuid4()
    assert ToolApprovalBulkApprove(approval_ids=[a, b, a]).approval_ids == [a, b]
    with pytest.raises(ValidationError):
        ToolApprovalBulkApprove(approval_ids=[])


@pytest.mark.asyncio
async def test_a_call_that_ran_when_the_turn_paused_is_handed_back_not_run_again():
    called: list = []

    async def handler(args, *, call_context):
        called.append(args)
        return {"saved": True}

    kept = {"type": "tool_result", "tool_use_id": "w", "content": "{\"written\": 1}"}
    blocks, _terminal, _tv = await _runner()._execute_tool_uses(
        [_tool_use("w"), _tool_use("g")],
        decisions={"g": _approval("g", ToolApprovalStatus.approved)},
        system_by_name={"log_care_event": _tool(handler)},
        call_context={},
        emitter=_FakeEmitter(),
        node_id="chat",
        already_ran={"w": kept},
    )

    assert blocks[0] is kept  # the write that ran at the pause, as it was
    assert len(called) == 1  # only the approved call runs now
    assert blocks[1]["tool_use_id"] == "g"
