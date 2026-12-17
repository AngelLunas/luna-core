"""A tool call reads the same on every turn: its input comes back from JSONB
with the keys reordered, and rendered as it came the prompt cache matched only
up to a turn's first tool call."""
from __future__ import annotations

from luna_core.llm.base import key_sorted
from luna_core.llm.providers.anthropic import _canonical_to_anthropic_messages
from luna_core.llm.providers.generic import _canonical_to_responses_input


def _history(call_input: dict) -> list[dict]:
    return [
        {"role": "user", "content": [{"type": "text", "text": "¿qué tiene?"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "search", "input": call_input}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]},
    ]


AS_WRITTEN = {"query": "hojas", "nudges": {"windows": [{"to": "17:00", "from": "08:00"}], "why": "x"}, "limit": 5}
FROM_JSONB = {"limit": 5, "query": "hojas", "nudges": {"why": "x", "windows": [{"from": "08:00", "to": "17:00"}]}}


def test_keys_sort_all_the_way_down():
    assert list(key_sorted(AS_WRITTEN)) == ["limit", "nudges", "query"]
    assert list(key_sorted(AS_WRITTEN)["nudges"]["windows"][0]) == ["from", "to"]
    assert key_sorted([3, {"b": 1, "a": 2}]) == [3, {"a": 2, "b": 1}]


def test_the_same_call_renders_the_same_for_openai():
    assert _canonical_to_responses_input(_history(AS_WRITTEN)) == _canonical_to_responses_input(_history(FROM_JSONB))


def test_the_same_call_renders_the_same_for_claude():
    a = _canonical_to_anthropic_messages(_history(AS_WRITTEN), None, tools_declared=True)
    b = _canonical_to_anthropic_messages(_history(FROM_JSONB), None, tools_declared=True)
    assert repr(a) == repr(b)
