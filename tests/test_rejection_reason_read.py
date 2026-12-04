"""A card turned down with words is read as what the user wrote: while a card
waits, «Cambiar algo» is the only box they can type in, and most of what they
type there is a correction, a question or a new fact — read as a plain refusal,
the model dropped the call and answered none of it."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from luna_core.engine.agent import AgentRunner
from luna_core.models.tool_approval import ToolApprovalStatus


class _Emitter:
    async def emit(self, event_type, node_id=None, payload=None):
        return SimpleNamespace(sequence=1)


async def _rejected(reason: str | None) -> dict:
    runner = AgentRunner(llm_router=SimpleNamespace(), mcp_client=SimpleNamespace())
    decision = SimpleNamespace(status=ToolApprovalStatus.rejected.value, reason=reason)
    blocks, _, _ = await runner._execute_tool_uses(
        [{"type": "tool_use", "id": "c1", "name": "complete_suggestion", "input": {}}],
        decisions={"c1": decision}, system_by_name={}, call_context={}, emitter=_Emitter(), node_id="n",
    )
    return blocks[0]


@pytest.mark.asyncio
async def test_what_they_wrote_goes_back_as_their_words_to_answer():
    block = await _rejected("¿Sería bajarle tanto la luz si ahora está a 40 cm?")
    assert "They wrote: «¿Sería bajarle tanto la luz si ahora está a 40 cm?»" in block["content"]
    assert "answer what they wrote first" in block["content"]
    assert block["is_error"] is True


@pytest.mark.asyncio
async def test_a_plain_no_stays_a_refusal():
    block = await _rejected(None)
    assert block["content"] == "The user rejected this tool call and it was not run."
