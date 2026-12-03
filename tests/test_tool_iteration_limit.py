"""A review that writes many cards needs more tool rounds than a chat turn:
the cap is set per agent, by name, and every other agent keeps the default."""
from __future__ import annotations

from luna_core.core.config import settings
from luna_core.engine.agent import MAX_TOOL_ITERATIONS, tool_iteration_limit


def test_an_agent_named_in_the_setting_gets_its_own_cap(monkeypatch):
    monkeypatch.setattr(settings, "agent_tool_iterations", '{"savia-ronda": 24}')
    assert tool_iteration_limit("savia-ronda") == 24
    assert tool_iteration_limit("savia-mentor") == MAX_TOOL_ITERATIONS


def test_no_setting_or_a_bad_one_keeps_the_default(monkeypatch):
    monkeypatch.setattr(settings, "agent_tool_iterations", "")
    assert tool_iteration_limit("savia-ronda") == MAX_TOOL_ITERATIONS
    monkeypatch.setattr(settings, "agent_tool_iterations", "not json")
    assert tool_iteration_limit("savia-ronda") == MAX_TOOL_ITERATIONS
    monkeypatch.setattr(settings, "agent_tool_iterations", '{"savia-ronda": 0}')
    assert tool_iteration_limit("savia-ronda") == MAX_TOOL_ITERATIONS
