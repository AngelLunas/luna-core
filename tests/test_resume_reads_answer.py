"""A turn paused for approval showed its words beside the cards: on the
resume they go back to the model as the answer it gave (``final_answer``),
so what it writes after the decided calls is only what they changed — not
the reply again. A model with no phases is replayed untouched."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine import agent as agent_mod
from luna_core.engine.agent import AgentRunner


class _Emitter:
    async def emit(self, event_type, node_id=None, payload=None):
        return SimpleNamespace(sequence=1)

    async def save_message(self, node_id=None, role=None, content=None):
        return None


def _paused(phase: str | None) -> dict:
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "…"},
            {"type": "text", "text": "Lo que veo y qué hacer.", **({"phase": phase} if phase else {})},
            {"type": "tool_use", "id": "c1", "name": "schedule_reminder", "input": {"title": "Revisar"}},
        ],
    }


async def _resume(monkeypatch, paused: dict) -> list[dict]:
    runner = AgentRunner(llm_router=SimpleNamespace(), mcp_client=SimpleNamespace())
    seen: dict = {}

    async def decisions(db, scope_id):
        return {}

    async def resolve_tools(db, agent_id, context_tool_names):
        return [], {}

    async def execute(tool_uses, **kwargs):
        return [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}], False, None

    async def run(**kwargs):
        seen["history"] = kwargs["history"]
        return "done"

    monkeypatch.setattr(agent_mod, "decisions_by_tool_use", decisions)
    monkeypatch.setattr(runner, "_resolve_tools", resolve_tools)
    monkeypatch.setattr(runner, "_execute_tool_uses", execute)
    monkeypatch.setattr(runner, "run", run)
    user = {"role": "user", "content": [{"type": "text", "text": "¿Qué tiene?"}]}
    await runner.resume(
        agent=SimpleNamespace(id=uuid.uuid4(), name="savia-doctor"),
        history=[user, paused], scope_id=uuid.uuid4(), node_id="n",
        emitter=_Emitter(), db=None, redis=None,
    )
    return seen["history"]


@pytest.mark.asyncio
async def test_the_words_read_beside_the_cards_go_back_as_the_answer(monkeypatch):
    history = await _resume(monkeypatch, _paused("commentary"))
    text = next(b for b in history[1]["content"] if b["type"] == "text")
    assert text["phase"] == "final_answer"
    assert history[-1]["content"][0]["type"] == "tool_result"
    # Only the replay changes: the stored message keeps the model's own mark.
    assert _paused("commentary")["content"][1]["phase"] == "commentary"


@pytest.mark.asyncio
async def test_a_model_with_no_phases_is_replayed_untouched(monkeypatch):
    paused = _paused(None)
    history = await _resume(monkeypatch, paused)
    assert history[1] == paused
