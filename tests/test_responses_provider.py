"""Unit tests for the Responses-API translation layer in the generic provider —
the pure converters that map canonical history/tools ↔ the Responses wire shape
and parse its output back to canonical blocks. No network, no DB."""
from __future__ import annotations

import json
from types import SimpleNamespace

from luna_core.llm.base import ToolDefinition
from luna_core.llm.providers.generic import (
    _ResponsesUsage,
    _canonical_to_responses_input,
    _has_tool_search,
    _responses_output_to_blocks,
    _tools_to_responses,
)


# --- _tools_to_responses ----------------------------------------------------

def test_tools_to_responses_builtin_first_then_functions():
    tools = [ToolDefinition(name="get_plant", description="d", input_schema={"type": "object"})]
    out = _tools_to_responses(tools, ["web_search"])
    assert out[0] == {"type": "web_search"}  # built-in first
    assert out[1] == {
        "type": "function",
        "name": "get_plant",
        "description": "d",
        "parameters": {"type": "object"},
        "strict": False,
    }


def test_tools_to_responses_no_builtin():
    out = _tools_to_responses(
        [ToolDefinition(name="f", description="", input_schema={})], None
    )
    assert len(out) == 1 and out[0]["type"] == "function"
    # empty schema is filled with a valid object schema
    assert out[0]["parameters"] == {"type": "object", "properties": {}}


# --- _canonical_to_responses_input ------------------------------------------

def test_input_user_text_becomes_input_text_part():
    items = _canonical_to_responses_input(
        [{"role": "user", "content": [{"type": "text", "text": "hola"}]}]
    )
    assert items == [{"role": "user", "content": [{"type": "input_text", "text": "hola"}]}]


def test_input_tool_use_and_result_become_function_call_pair_in_order():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "diagnose"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "c1", "name": "inspect_image", "input": {"media_ids": ["m1"]}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "white powder"}],
        },
    ]
    items = _canonical_to_responses_input(messages)
    call = next(i for i in items if i.get("type") == "function_call")
    output = next(i for i in items if i.get("type") == "function_call_output")
    assert call["call_id"] == "c1" and call["name"] == "inspect_image"
    assert json.loads(call["arguments"]) == {"media_ids": ["m1"]}
    assert output["call_id"] == "c1" and output["output"] == "white powder"
    # the call must precede its output
    assert items.index(call) < items.index(output)


def test_input_assistant_text_and_nonstr_tool_result():
    messages = [
        {"role": "assistant", "content": [{"type": "text", "text": "let me look"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c9", "content": {"ok": True}}]},
    ]
    items = _canonical_to_responses_input(messages)
    assert {"type": "message", "role": "assistant", "content": "let me look"} in items
    out = next(i for i in items if i.get("type") == "function_call_output")
    assert json.loads(out["output"]) == {"ok": True}  # dict serialized to JSON


def test_input_image_resolved_vs_note():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "media_id": "seen"},
                {"type": "image", "media_id": "unseen"},
            ],
        }
    ]
    items = _canonical_to_responses_input(messages, {"seen": "data:image/png;base64,X"})
    parts = items[0]["content"]
    assert {"type": "input_image", "image_url": "data:image/png;base64,X"} in parts
    notes = [p["text"] for p in parts if p["type"] == "input_text"]
    assert "[image attached: img-1 (shown below)]" in notes  # the rendered one
    assert "[image attached: img-2]" in notes  # the unresolved one, label only


# --- _responses_output_to_blocks --------------------------------------------

def _part(text, urls=()):
    return SimpleNamespace(
        type="output_text",
        text=text,
        annotations=[SimpleNamespace(type="url_citation", url=u) for u in urls],
    )


def test_output_message_with_citations_appends_sources():
    resp = SimpleNamespace(
        output=[SimpleNamespace(type="message", content=[_part("powdery mildew", ["http://a", "http://b"])])]
    )
    blocks, thinking = _responses_output_to_blocks(resp)
    assert thinking is None
    assert len(blocks) == 1 and blocks[0]["type"] == "text"
    assert blocks[0]["text"].startswith("powdery mildew")
    assert blocks[0]["text"].endswith("- <http://a>\n- <http://b>")
    assert "Sources" not in blocks[0]["text"]


def test_citations_already_inline_are_not_repeated_and_lose_the_tracking():
    """A Spanish reply ended in «Sources: …?utm_source=openai» after citing the
    same links inline, tracking parameter and all (Savia, 2026-12-03)."""
    text = ("Parece una *Ipomoea*. ([nparks.gov.sg](https://nparks.gov.sg/flora/1434?utm_source=openai)) "
            "Ver ([iceers.org](https://iceers.org/x/?a=1&utm_source=openai))")
    resp = SimpleNamespace(output=[SimpleNamespace(type="message", content=[_part(
        text, ["https://nparks.gov.sg/flora/1434?utm_source=openai", "https://iceers.org/x/?a=1&utm_source=openai"])])])
    blocks, _ = _responses_output_to_blocks(resp)
    out = blocks[0]["text"]
    assert "utm_source" not in out and "Sources" not in out
    assert out.endswith("(https://iceers.org/x/?a=1))")
    assert "(https://nparks.gov.sg/flora/1434)" in out


def test_output_function_call_becomes_tool_use():
    resp = SimpleNamespace(
        output=[SimpleNamespace(type="function_call", call_id="c1", name="save_diagnosis", arguments='{"verdict":"x"}')]
    )
    blocks, _ = _responses_output_to_blocks(resp)
    assert blocks == [
        {"type": "tool_use", "id": "c1", "name": "save_diagnosis", "input": {"verdict": "x"}}
    ]


def test_output_bad_function_args_fall_back_to_raw():
    resp = SimpleNamespace(
        output=[SimpleNamespace(type="function_call", call_id="c2", name="f", arguments="not json")]
    )
    blocks, _ = _responses_output_to_blocks(resp)
    assert blocks[0]["input"] == {"_raw": "not json"}


def test_output_reasoning_thinking_and_websearch_kept_in_order():
    resp = SimpleNamespace(
        output=[
            SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text="weighing options")]),
            SimpleNamespace(
                type="web_search_call",
                id="ws_1",
                action=SimpleNamespace(
                    query="powdery mildew cure",
                    queries=["powdery mildew cure", "neem oil dosage", ""],
                ),
            ),
            SimpleNamespace(type="message", content=[_part("answer")]),
        ]
    )
    blocks, thinking = _responses_output_to_blocks(resp)
    assert thinking == "weighing options"
    types = [b["type"] for b in blocks]
    # web_search_call is kept in place so it renders in the order it ran.
    assert types == ["thinking", "web_search_call", "text"]
    ws = blocks[1]
    assert ws["id"] == "ws_1"
    # query + queries deduped, blanks dropped.
    assert ws["queries"] == ["powdery mildew cure", "neem oil dosage"]


def test_output_websearch_without_action_yields_empty_queries():
    resp = SimpleNamespace(output=[SimpleNamespace(type="web_search_call", id="ws_2")])
    blocks, _ = _responses_output_to_blocks(resp)
    assert blocks == [{"type": "web_search_call", "id": "ws_2", "queries": []}]


# --- _ResponsesUsage adapter -------------------------------------------------

def test_responses_usage_adapter_maps_fields():
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        input_tokens_details=SimpleNamespace(cached_tokens=40),
    )
    a = _ResponsesUsage(usage)
    assert a.prompt_tokens == 100
    assert a.completion_tokens == 20
    assert a.total_tokens == 120
    assert a.prompt_tokens_details.cached_tokens == 40


def test_responses_usage_adapter_handles_missing_details():
    a = _ResponsesUsage(SimpleNamespace(input_tokens=5, output_tokens=1, total_tokens=6))
    assert a.prompt_tokens == 5
    assert a.prompt_tokens_details.cached_tokens is None


def test_responses_builtins_drop_tools_the_api_cannot_run():
    # An agent's builtin list is shared across providers; the CLI-only
    # web_fetch must not reach the Responses API (it would 400 the turn).
    from luna_core.llm.providers.generic import _responses_builtins

    assert _responses_builtins(["web_search", "web_fetch", "web_search"]) == [
        "web_search"
    ]
    assert _responses_builtins(["web_fetch"]) == []
    assert _responses_builtins(None) == []


# --- the caller's timezone -------------------------------------------------

def test_tools_to_responses_web_search_carries_the_callers_timezone():
    out = _tools_to_responses([], ["web_search", "file_search"], timezone="America/Bogota")
    assert out == [
        {"type": "web_search", "user_location": {"type": "approximate", "timezone": "America/Bogota"}},
        {"type": "file_search"},
    ]


def test_tools_to_responses_without_a_timezone_sends_no_location():
    assert _tools_to_responses([], ["web_search"]) == [{"type": "web_search"}]


def test_every_provider_takes_the_callers_timezone():
    import inspect

    from luna_core.llm.base import BaseLLMProvider
    from luna_core.llm.providers.anthropic import AnthropicProvider
    from luna_core.llm.providers.claude_cli import ClaudeCLIProvider
    from luna_core.llm.providers.generic import GenericProvider
    from luna_core.llm.router import LLMRouter

    impls = (BaseLLMProvider, GenericProvider, ClaudeCLIProvider, AnthropicProvider, LLMRouter)
    for impl in impls:
        params = inspect.signature(impl.complete).parameters
        assert "timezone" in params, impl.__name__
        assert "reasoning_effort" in params, impl.__name__


def test_openai_effort_only_for_reasoning_models_and_capped_at_high():
    from luna_core.llm.providers.generic import _openai_effort

    assert _openai_effort("gpt-5.4", "medium") == "medium"
    assert _openai_effort("o3", "max") == "high"
    assert _openai_effort("gpt-4.1", "high") is None
    assert _openai_effort("gpt-5.4", None) is None
    assert _openai_effort("gpt-5.4", "none") == "low"


def test_function_tools_with_an_effort_on_a_reasoning_model_need_responses():
    from luna_core.llm.base import ToolDefinition
    from luna_core.llm.providers.generic import _needs_responses

    tool = [ToolDefinition(name="t", description="d", input_schema={"type": "object", "properties": {}})]
    assert _needs_responses("gpt-5.6-luna", tool, None, "medium")
    assert not _needs_responses("gpt-5.6-luna", [], None, "medium")  # no tools: chat completions take it
    assert not _needs_responses("gpt-5.6-luna", tool, None, None)  # no effort sent
    assert not _needs_responses("openai/gpt-5.6-luna", tool, None, "medium")  # behind OpenRouter
    assert _needs_responses("anything", [], ["web_search"], None)  # built-ins only run there


def test_router_effort_maps_onto_openrouters_scale():
    from luna_core.llm.base import NO_REASONING
    from luna_core.llm.providers.generic import _router_effort

    assert _router_effort("medium") == "medium"
    assert _router_effort("max") == "high"
    assert _router_effort(NO_REASONING) == "low"
    assert _router_effort(None) is None


def test_tools_to_responses_leaves_optional_fields_optional():
    # strict (the Responses default) makes every field required, so the model
    # sends a stand-in for each optional one.
    out = _tools_to_responses([ToolDefinition(name="f", description="", input_schema={})], None)
    assert out[0]["strict"] is False


def test_the_gpt6_family_is_a_reasoning_family():
    # gpt-6-luna missed the prefix list: it got a temperature, no effort and
    # chat completions instead of Responses for tools.
    from luna_core.llm.providers.generic import _fixed_temperature_model, _needs_responses, _openai_effort
    assert _fixed_temperature_model("gpt-6-luna") and _fixed_temperature_model("gpt-6.2-sol")
    assert _openai_effort("gpt-6-luna", "medium") == "medium"
    assert _needs_responses("gpt-6-luna", [object()], None, "medium")


# --- phase, namespace and the hosted tool search (gpt-5.4+) --------------------

def test_a_preamble_keeps_its_phase_and_a_call_its_namespace_both_ways():
    """A gpt-5.x preamble replayed without its phase reads as never answered:
    the model wrote the whole reply again after the tools (Savia's doctor,
    2026-12-03). A deferred tool's call is refused without its namespace."""
    resp = SimpleNamespace(output=[
        SimpleNamespace(type="message", phase="commentary", content=[_part("Miro el clima.")]),
        SimpleNamespace(type="tool_search_call", id="tsc_1", execution="server", call_id=None,
                        status="completed", arguments={"paths": ["get_weather"]}),
        SimpleNamespace(type="function_call", call_id="c1", name="get_weather", namespace="get_weather",
                        arguments='{"city": "Bogotá"}'),
    ])
    blocks, _ = _responses_output_to_blocks(resp)
    assert blocks[0] == {"type": "text", "text": "Miro el clima.", "phase": "commentary"}
    assert blocks[1]["type"] == "openai_item" and blocks[1]["item"]["type"] == "tool_search_call"
    assert "id" not in blocks[1]["item"]
    assert blocks[2]["namespace"] == "get_weather"
    items = _canonical_to_responses_input([{"role": "assistant", "content": blocks}])
    assert [i.get("type") for i in items] == ["message", "tool_search_call", "function_call"]
    assert items[0] == {"type": "message", "role": "assistant", "content": "Miro el clima.", "phase": "commentary"}
    assert items[2]["namespace"] == "get_weather"


def _tool(name: str, **kw) -> ToolDefinition:
    kw.setdefault("description", "d")
    return ToolDefinition(name=name, input_schema={"type": "object", "properties": {}}, **kw)


def test_deferred_tools_go_behind_the_tool_search_only_when_asked():
    tools = [_tool("get_plant"), _tool("log_training", deferred=True, group="care", group_description="Care acts.")]
    out = _tools_to_responses(tools, None, defer=True)
    assert out[0] == {"type": "tool_search"}
    assert out[1]["name"] == "get_plant" and "defer_loading" not in out[1]
    assert out[2]["type"] == "namespace" and out[2]["tools"][0]["defer_loading"] is True
    plain = _tools_to_responses(tools, None)
    assert all("defer_loading" not in t for t in plain) and [t["type"] for t in plain] == ["function", "function"]
    # Nothing deferred: no search either.
    assert _tools_to_responses(tools[:1], None, defer=True)[0]["type"] == "function"


def test_deferred_tools_are_offered_by_topic_never_alone():
    """A deferred function left alone becomes a namespace of its own name,
    which the model loses track of once its search lies a few messages back:
    each goes inside its topic, and one with no topic inside a shared one."""
    tools = [
        _tool("read_guide"),
        _tool("create_plant", deferred=True, group="plants", group_description="The grower's plants.",
              description="Create one plant or several. Leave the name out when none was given."),
        _tool("register_product", deferred=True, group="products", group_description="Products."),
        _tool("update_plant", deferred=True, group="plants", group_description="The grower's plants.",
              description="Correct a value\non an existing plant."),
        _tool("odd_one", deferred=True),
    ]
    out = _tools_to_responses(tools, None, defer=True)
    assert [t.get("name") or t["type"] for t in out] == ["tool_search", "read_guide", "plants", "products", "more_tools"]
    plants = out[2]
    assert [t["name"] for t in plants["tools"]] == ["create_plant", "update_plant"]
    assert all(t["defer_loading"] is True and t["type"] == "function" for t in plants["tools"])
    # Unloaded, the model sees only the namespace's description: it names each tool.
    assert plants["description"] == (
        "The grower's plants. Its tools — create_plant: Create one plant or several.; "
        "update_plant: Correct a value on an existing plant."
    )
    assert [t["name"] for t in out[4]["tools"]] == ["odd_one"]
    # Without the search the topics change nothing: plain functions.
    assert all(t["type"] == "function" for t in _tools_to_responses(tools, None))


def test_the_tool_search_exists_from_gpt_5_4():
    assert _has_tool_search("gpt-5.6-luna") and _has_tool_search("gpt-5.4") and _has_tool_search("gpt-6-luna")
    assert not _has_tool_search("gpt-5.3-codex") and not _has_tool_search("gpt-4.1") and not _has_tool_search(None)
