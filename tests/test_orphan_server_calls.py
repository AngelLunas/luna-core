"""A server-tool call stored without its result never goes back to the API:
the request would be refused whole, and every later turn with it."""
from luna_core.llm.providers.anthropic import _canonical_to_anthropic_messages


def _msgs(blocks):
    return [
        {"role": "user", "content": [{"type": "text", "text": "Compré esta maceta"}]},
        {"role": "assistant", "content": blocks},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}]},
    ]


CALL = {"type": "native", "native": {"id": "srvtoolu_1", "name": "tool_search_tool_regex",
                                      "type": "server_tool_use", "input": {"pattern": "maceta"}}}
RESULT = {"type": "native", "native": {"type": "tool_search_tool_result", "tool_use_id": "srvtoolu_1",
                                        "content": {"type": "tool_search_tool_search_result", "tool_references": []}}}
FIND = {"type": "tool_use", "id": "toolu_1", "name": "find", "input": {"query": "maceta"}}


def _types(out):
    return [b.get("type") for b in out[1]["content"]]


def test_a_call_without_its_result_is_left_out():
    out = _canonical_to_anthropic_messages(_msgs([CALL, FIND]), None, tools_declared=True, loadable=frozenset({"find"}))
    assert _types(out) == ["tool_use"]


def test_a_call_with_its_result_goes_as_written():
    out = _canonical_to_anthropic_messages(_msgs([CALL, RESULT, FIND]), None, tools_declared=True,
                                           loadable=frozenset({"find"}))
    assert _types(out) == ["server_tool_use", "tool_search_tool_result", "tool_use"]


def test_a_result_without_its_call_is_left_out():
    out = _canonical_to_anthropic_messages(_msgs([RESULT, FIND]), None, tools_declared=True, loadable=frozenset({"find"}))
    assert _types(out) == ["tool_use"]
