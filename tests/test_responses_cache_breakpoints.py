"""On gpt-5.6 and later the implicit prompt cache only matches the whole
previous request: the instructions every conversation shares are cached only
where an explicit breakpoint marks them, and top-level ``instructions`` cannot
carry one. The system goes as developer messages instead — its stable part
marked, the host's per-user context after the mark."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from luna_core.core.config import settings
from luna_core.llm.base import SYSTEM_CONTEXT_SPLIT
from luna_core.llm.providers.generic import (
    GenericProvider,
    _ResponsesUsage,
    _system_as_developer_items,
    _takes_cache_breakpoints,
)

STABLE = "Role: doctor\n\nYou are the plant doctor."
CONTEXT = "[PLACE] Pereira\n\n[GROWER PROFILE] …"


def test_breakpoints_from_gpt_5_6_on():
    for model in ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-6-luna", "gpt-6.1-terra", "GPT-6.2-sol"):
        assert _takes_cache_breakpoints(model), model
    for model in ("gpt-5.5", "gpt-5", "gpt-5-chat-latest", "gpt-4.1", "o3", "openai/gpt-5.6-luna", None, ""):
        assert not _takes_cache_breakpoints(model), model


def test_the_stable_part_is_marked_and_the_context_follows_unmarked():
    items = _system_as_developer_items(f"{STABLE}{SYSTEM_CONTEXT_SPLIT}{CONTEXT}", "12h")
    assert items == [
        {"role": "developer", "content": [{
            "type": "input_text", "text": STABLE,
            "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"},
        }]},
        {"role": "developer", "content": [{"type": "input_text", "text": CONTEXT}]},
    ]


def test_a_system_with_no_context_is_one_marked_message():
    items = _system_as_developer_items(STABLE, "30m")
    assert len(items) == 1
    assert items[0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit", "ttl": "30m"}


def test_usage_reports_the_tokens_written_to_the_cache():
    usage = SimpleNamespace(
        input_tokens=120_000, output_tokens=400, total_tokens=120_400,
        input_tokens_details=SimpleNamespace(cached_tokens=95_000, cache_write_tokens=25_000),
    )
    details = _ResponsesUsage(usage).prompt_tokens_details
    assert details.cached_tokens == 95_000
    assert details.cache_write_tokens == 25_000


def test_usage_reads_the_write_from_an_sdk_model_that_does_not_know_it():
    details = SimpleNamespace(cached_tokens=10, model_extra={"cache_write_tokens": 7})
    usage = SimpleNamespace(input_tokens=17, output_tokens=1, total_tokens=18, input_tokens_details=details)
    assert _ResponsesUsage(usage).prompt_tokens_details.cache_write_tokens == 7


class _Sent(Exception):
    pass


class _Redis:
    async def exists(self, *_):
        return 0

    async def delete(self, *_):
        return 0


def _capturing(base_url: str = "https://api.openai.com/v1"):
    prov = GenericProvider(api_key="x", base_url=base_url)
    sent: dict = {}

    async def create(**req):
        sent.update(req)
        raise _Sent

    async def anything(*_a, **_k):
        return {}

    prov._chat_client = SimpleNamespace(responses=SimpleNamespace(create=create), base_url=base_url)
    prov._emit = anything
    prov._write_inflight_meta = anything
    prov._resolve_image_urls = anything
    return prov, sent


async def _send(prov, model: str, system: str) -> None:
    with pytest.raises(_Sent):
        await prov._complete_via_responses(
            messages=[{"role": "user", "content": [{"type": "text", "text": "hola"}]}],
            system=system, tools=[], model=model, run_id=uuid.uuid4(), node_id="n",
            redis=_Redis(), make_io=None, image_resolver=None, builtin_tools=None,
        )


@pytest.mark.asyncio
async def test_gpt_5_6_gets_the_system_as_marked_developer_messages():
    prov, sent = _capturing()
    await _send(prov, "gpt-5.6-luna", f"{STABLE}{SYSTEM_CONTEXT_SPLIT}{CONTEXT}")
    assert "instructions" not in sent
    first, second, user = sent["input"]
    assert first["role"] == "developer" and first["content"][0]["text"] == STABLE
    assert first["content"][0]["prompt_cache_breakpoint"]["mode"] == "explicit"
    assert second == {"role": "developer", "content": [{"type": "input_text", "text": CONTEXT}]}
    assert user["role"] == "user"


@pytest.mark.asyncio
async def test_an_older_model_keeps_top_level_instructions_without_the_split():
    prov, sent = _capturing()
    await _send(prov, "gpt-5.5", f"{STABLE}{SYSTEM_CONTEXT_SPLIT}{CONTEXT}")
    assert sent["instructions"] == f"{STABLE}\n\n{CONTEXT}"
    assert [i["role"] for i in sent["input"]] == ["user"]


@pytest.mark.asyncio
async def test_openrouter_keeps_top_level_instructions():
    prov, sent = _capturing("https://openrouter.ai/api/v1")
    await _send(prov, "gpt-5.6-luna", STABLE)
    assert sent["instructions"] == STABLE
    assert [i["role"] for i in sent["input"]] == ["user"]


@pytest.mark.asyncio
async def test_the_switch_turns_the_marks_off(monkeypatch):
    monkeypatch.setattr(settings, "responses_cache_breakpoints", False)
    prov, sent = _capturing()
    await _send(prov, "gpt-5.6-luna", STABLE)
    assert sent["instructions"] == STABLE
