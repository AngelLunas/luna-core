"""A run may offer only some of the agent's tools, and say which load on
demand: a host that runs one agent in passes with different jobs sends each
pass the tools its job uses, so each call carries only those definitions."""
from __future__ import annotations

import asyncio
import uuid

from luna_core.engine.agent import AgentRunner
from luna_core.mcp.system_tools.registry import SystemTool, SystemToolRegistry


async def _noop(args, **_kw):
    return {}


def _runner(granted: set[str], deferred: set[str]) -> AgentRunner:
    registry = SystemToolRegistry()
    for name in ("suggest", "reschedule_task", "archive_task", "get_history", "update_task"):
        registry.register(SystemTool(name=name, description=f"{name} does it.", input_schema={"type": "object"},
                                     handler=_noop, scope="catalog"))
    runner = AgentRunner(llm_router=None, mcp_client=None, system_tool_registry=registry)  # type: ignore[arg-type]

    async def allowed(_db, _agent_id):
        return set(granted)

    async def deferred_names(_db, _agent_id):
        return set(deferred)

    class _Mcp:
        async def list_tools(self):
            return []

    runner._allowed_tool_names = allowed  # type: ignore[method-assign]
    runner._deferred_tool_names = deferred_names  # type: ignore[method-assign]
    runner._mcp = _Mcp()
    return runner


GRANTED = {"suggest", "reschedule_task", "archive_task", "get_history", "update_task"}
AGENT = uuid.uuid4()


def _resolve(runner, **kw):
    return asyncio.run(runner._resolve_tools(None, AGENT, None, **kw))


def test_without_a_subset_every_granted_tool_is_offered():
    tools, by_name = _resolve(_runner(GRANTED, {"update_task"}))
    assert {t.name for t in tools} == GRANTED
    assert {t.name for t in tools if t.deferred} == {"update_task"}
    assert set(by_name) == GRANTED


def test_a_subset_offers_and_runs_only_those_tools():
    tools, by_name = _resolve(_runner(GRANTED, set()), tool_names=["suggest", "get_history", "not_granted"])
    assert {t.name for t in tools} == {"suggest", "get_history"}
    # A tool outside the pass's set cannot be run either.
    assert set(by_name) == {"suggest", "get_history"}


def test_a_pass_says_what_loads_on_demand():
    tools, _ = _resolve(_runner(GRANTED, {"update_task"}),
                        tool_names=["reschedule_task", "update_task", "archive_task"], deferred_names=["archive_task"])
    assert {t.name: t.deferred for t in tools} == {
        "reschedule_task": False, "update_task": False, "archive_task": True,
    }
