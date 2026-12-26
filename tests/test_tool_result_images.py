"""A tool hands the model pictures with its result: they leave the text, ride
the tool_result block and every provider shows them under their note."""
from __future__ import annotations

import pytest

from luna_core.engine.agent import _after_words, _invoke_system_tool
from luna_core.llm.providers._turn import StreamingTurnProvider
from luna_core.llm.providers.anthropic import _canonical_to_anthropic_messages
from luna_core.llm.providers.generic import _canonical_to_openai_messages, _canonical_to_responses_input
from luna_core.mcp.system_tools.registry import TOOL_IMAGES, SystemTool

URL = "data:image/jpeg;base64,AAAA"
HISTORY = [
    {"role": "user", "content": [{"type": "text", "text": "mirá"}, {"type": "image", "media_id": "new"}]},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "view_photos", "input": {}}]},
    {"role": "user", "content": [{
        "type": "tool_result", "tool_use_id": "t1", "content": '{"shown": 2}',
        "images": [{"media_id": "old", "note": "photo of 9 Dec"}, {"media_id": "gone", "note": "photo of 1 Dec"}],
    }]},
]
SHOWN = {"new": URL, "old": URL}


def _tool(result):
    async def handler(_args, *, call_context):
        return result

    return SystemTool(name="view_photos", description="", input_schema={}, handler=handler, scope="catalog")


@pytest.mark.asyncio
async def test_the_pictures_leave_the_text():
    text, is_error, images = await _invoke_system_tool(
        _tool({"shown": 1, TOOL_IMAGES: [{"media_id": 7, "note": "photo of 9 Dec"}]}), {}, {})
    assert (text, is_error) == ('{"shown": 1}', False)
    assert images == [{"media_id": "7", "note": "photo of 9 Dec"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["words", {"a": 1}, {"error": "no"}])
async def test_a_result_with_no_pictures_carries_none(result):
    assert (await _invoke_system_tool(_tool(result), {}, {}))[2] == []


@pytest.mark.asyncio
async def test_the_resolver_is_asked_for_them_too():
    asked = []

    async def resolver(media_id):
        asked.append(media_id)
        return SHOWN.get(media_id)

    urls = await StreamingTurnProvider()._resolve_image_urls(HISTORY, resolver)
    assert urls == SHOWN and asked == ["new", "old", "gone"]


def test_responses_shows_each_under_its_note():
    out = next(i for i in _canonical_to_responses_input(HISTORY, SHOWN) if i.get("type") == "function_call_output")
    assert out["output"] == [
        {"type": "input_text", "text": '{"shown": 2}'},
        {"type": "input_text", "text": "[photo of 9 Dec (shown below)]"},
        {"type": "input_image", "image_url": URL},
        {"type": "input_text", "text": "[photo of 1 Dec (not in view)]"},
    ]


def test_responses_with_none_in_view_stays_text():
    out = next(i for i in _canonical_to_responses_input(HISTORY, None) if i.get("type") == "function_call_output")
    assert out["output"] == '{"shown": 2}\n[photo of 9 Dec (not in view)]\n[photo of 1 Dec (not in view)]'


def test_chat_completions_shows_them_after_the_results():
    tool, user = _canonical_to_openai_messages(HISTORY, "", SHOWN)[-2:]
    assert tool["role"] == "tool" and tool["content"].endswith("[photo of 1 Dec (not in view)]")
    assert user["role"] == "user"
    assert user["content"] == [
        {"type": "text", "text": "[photo of 9 Dec (shown below)]"},
        {"type": "image_url", "image_url": {"url": URL}},
    ]


def test_anthropic_shows_them_inside_the_result():
    last = _canonical_to_anthropic_messages(HISTORY, SHOWN, tools_declared=True)[-1]
    body = last["content"][0]["content"]
    assert [b["type"] for b in body] == ["text", "text", "image", "text"]


def test_a_label_still_counts_only_the_users_photos():
    history = [*HISTORY, {"role": "user", "content": [{"type": "image", "media_id": "newer"}]}]
    text = str(_canonical_to_responses_input(history, SHOWN))
    assert "img-2" in text and "img-3" not in text


def test_a_note_added_to_the_result_keeps_its_pictures():
    block = HISTORY[2]["content"][0]
    assert _after_words([block])[0]["images"] == block["images"]
