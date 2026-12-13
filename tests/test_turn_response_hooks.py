"""The host hooks after a turn: the metering hook after a finished one, the
suspended hook after one that paused on an approval card."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from luna_core.engine.agent import SuspendedForApproval
from luna_core.routers import conversations as conv_router


def _request(**hooks):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(**hooks)))


@pytest.fixture
def no_pending(monkeypatch):
    async def _none(*_a, **_k):
        return []

    monkeypatch.setattr(conv_router, "list_approvals", _none)


@pytest.mark.asyncio
async def test_paused_turn_fires_the_suspended_hook_only(no_pending):
    seen: dict[str, list] = {"metering": [], "suspended": []}

    async def metering(ctx):
        seen["metering"].append(ctx)

    async def suspended(ctx):
        seen["suspended"].append(ctx)

    cid = uuid.uuid4()
    resp = await conv_router._turn_response(
        None, _request(chat_metering_hook=metering, chat_suspended_hook=suspended),
        cid, SimpleNamespace(name="doctor"), uuid.uuid4(), SuspendedForApproval(),
    )
    assert resp.status == "awaiting_approval"
    assert seen["metering"] == []
    assert [c.conversation_id for c in seen["suspended"]] == [cid]


@pytest.mark.asyncio
async def test_a_failing_suspended_hook_never_costs_the_response(no_pending):
    async def boom(_ctx):
        raise RuntimeError("down")

    resp = await conv_router._turn_response(
        None, _request(chat_suspended_hook=boom),
        uuid.uuid4(), SimpleNamespace(name="doctor"), uuid.uuid4(), SuspendedForApproval(),
    )
    assert resp.status == "awaiting_approval"


@pytest.mark.asyncio
async def test_finished_turn_fires_the_metering_hook_only():
    seen: dict[str, int] = {"metering": 0, "suspended": 0}

    async def metering(_ctx):
        seen["metering"] += 1

    async def suspended(_ctx):
        seen["suspended"] += 1

    resp = await conv_router._turn_response(
        None, _request(chat_metering_hook=metering, chat_suspended_hook=suspended),
        uuid.uuid4(), SimpleNamespace(name="doctor"), uuid.uuid4(), "listo",
    )
    assert resp.status == "completed"
    assert seen == {"metering": 1, "suspended": 0}
