"""A turn whose words the user read beside the approval cards resumes
knowing it gave its reply: the decided calls come back saying so, and the
loop counts the turn as spoken — a mentor whose approved call was followed
by two more wrote its whole answer again. A card turned down with words is
new and is answered."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine import agent as agent_mod
from luna_core.engine.agent import _ALREADY_READ, _REPLY_READ, AgentRunner, _after_reply
from luna_core.models.tool_approval import ToolApproval, ToolApprovalStatus


def _result(tid: str, content: str, error: bool = False) -> dict:
    return {"type": "tool_result", "tool_use_id": tid, "content": content, **({"is_error": True} if error else {})}


def _decided(tid: str, status: ToolApprovalStatus, reason: str | None = None) -> ToolApproval:
    return ToolApproval(tool_use_id=tid, tool_name="update_product", status=status.value, reason=reason)


def test_the_last_result_that_ran_says_the_reply_was_read():
    out = _after_reply(
        [_result("a", json.dumps({"summary": "Corregí el producto"})), _result("b", "listo")],
        {"a": _decided("a", ToolApprovalStatus.approved)},
    )
    assert "reply_already_read" not in out[0]["content"]
    assert out[1]["content"].endswith(_REPLY_READ)
    # a JSON result stays JSON
    out = _after_reply([_result("a", json.dumps({"summary": "Corregí"}))], {})
    assert json.loads(out[0]["content"])["reply_already_read"] == _REPLY_READ


def test_a_call_that_failed_as_it_ran_is_fixed_with_no_new_words():
    out = _after_reply([_result("a", "falta el nombre", error=True)], {"a": _decided("a", ToolApprovalStatus.approved)})
    assert out[0]["content"].endswith(_ALREADY_READ)


def test_a_card_turned_down_with_words_is_answered():
    turned = _result("a", "The user did not approve this call… They wrote: «¿y la dosis?»", error=True)
    out = _after_reply(
        [turned, _result("b", "ok")],
        {"a": _decided("a", ToolApprovalStatus.rejected, reason="¿y la dosis?")},
    )
    assert out[0] == turned  # neither «fix it silently» nor «the reply was read»
    assert out[1]["content"] == "ok"


class _Emitter:
    def __init__(self) -> None:
        self.saved: list = []

    async def emit(self, event_type, node_id=None, payload=None):
        return SimpleNamespace(sequence=1)

    async def save_message(self, node_id=None, role=None, content=None):
        self.saved.append(content)


async def _resume(monkeypatch, paused: dict) -> tuple[dict, _Emitter]:
    runner = AgentRunner(llm_router=SimpleNamespace(), mcp_client=SimpleNamespace())
    seen: dict = {}

    async def decisions(db, scope_id):
        return {"c1": _decided("c1", ToolApprovalStatus.approved)}

    async def resolve_tools(db, agent_id, context_tool_names):
        return [], {}

    async def execute(tool_uses, **kwargs):
        return [_result("c1", json.dumps({"summary": "Corregí VAMP"}))], False, None

    async def run(**kwargs):
        seen.update(kwargs)
        return "done"

    monkeypatch.setattr(agent_mod, "decisions_by_tool_use", decisions)
    monkeypatch.setattr(runner, "_resolve_tools", resolve_tools)
    monkeypatch.setattr(runner, "_execute_tool_uses", execute)
    monkeypatch.setattr(runner, "run", run)
    emitter = _Emitter()
    await runner.resume(
        agent=SimpleNamespace(id=uuid.uuid4(), name="savia-mentor"),
        history=[{"role": "user", "content": [{"type": "text", "text": "¿Se lo puedo poner?"}]}, paused],
        scope_id=uuid.uuid4(), node_id="n", emitter=emitter, db=None, redis=None,
    )
    return seen, emitter


@pytest.mark.asyncio
async def test_resumed_after_its_words_the_turn_has_spoken(monkeypatch):
    paused = {"role": "assistant", "content": [
        {"type": "text", "text": "Sí, es el adecuado, pero no a los 10 días…"},
        {"type": "tool_use", "id": "c1", "name": "update_product", "input": {"name": "VAMP"}},
    ]}
    seen, emitter = await _resume(monkeypatch, paused)
    assert seen["spoke"] is True
    assert "reply_already_read" in emitter.saved[0][0]["content"]


@pytest.mark.asyncio
async def test_resumed_after_a_silent_pause_nothing_is_said_for_it(monkeypatch):
    paused = {"role": "assistant", "content": [
        {"type": "tool_use", "id": "c1", "name": "update_product", "input": {"name": "VAMP"}},
    ]}
    seen, emitter = await _resume(monkeypatch, paused)
    assert seen["spoke"] is False
    assert "reply_already_read" not in emitter.saved[0][0]["content"]
