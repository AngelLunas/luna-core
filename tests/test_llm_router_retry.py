"""The router retries transient provider failures (5xx, connection, or an error
streamed inside a 200 — the bare APIError OpenRouter raises mid-stream) but not
4xx client errors."""
from __future__ import annotations

import uuid

import httpx
import pytest
from openai import APIError, BadRequestError, InternalServerError

from luna_core.llm.router import LLMRouter


class _FakeProvider:
    def __init__(self, script: list) -> None:
        self._script = list(script)  # each item: exception to raise, or None = ok
        self.calls = 0

    async def complete(self, **_kwargs):
        self.calls += 1
        item = self._script.pop(0)
        if item is not None:
            raise item
        return [{"type": "text", "text": "ok"}]


def _router(provider: _FakeProvider, *, max_retries: int = 3) -> LLMRouter:
    r = LLMRouter(redis=None, session_factory=None, max_retries=max_retries)

    async def _resolve(_pid):
        return provider

    async def _no_rate_limit(_pid, _rid):
        return None

    r.resolve_chat_provider = _resolve  # type: ignore[assignment]
    r._enforce_rate_limit = _no_rate_limit  # type: ignore[assignment]
    r._backoff_delay = lambda _attempt: 0.0  # type: ignore[assignment]
    return r


def _req() -> httpx.Request:
    return httpx.Request("POST", "http://x/v1/chat/completions")


def _resp(status: int) -> httpx.Response:
    return httpx.Response(status, request=_req())


async def _call(router: LLMRouter):
    return await router.complete(
        provider_id=uuid.uuid4(),
        messages=[],
        system="",
        tools=[],
        temperature=0.0,
        model="m",
        output_schema=None,
        run_id=uuid.uuid4(),
        node_id="n",
    )


@pytest.mark.asyncio
async def test_retries_bare_apierror_then_succeeds():
    # The OpenRouter mid-stream case: a bare APIError with no status_code.
    bare = APIError("stream error", request=_req(), body=None)
    prov = _FakeProvider([bare, None])
    out = await _call(_router(prov))
    assert out == [{"type": "text", "text": "ok"}]
    assert prov.calls == 2  # one retry


@pytest.mark.asyncio
async def test_retries_5xx_then_succeeds():
    prov = _FakeProvider(
        [InternalServerError("boom", response=_resp(503), body=None), None]
    )
    out = await _call(_router(prov))
    assert out == [{"type": "text", "text": "ok"}]
    assert prov.calls == 2


@pytest.mark.asyncio
async def test_does_not_retry_4xx():
    prov = _FakeProvider([BadRequestError("bad", response=_resp(400), body=None), None])
    with pytest.raises(BadRequestError):
        await _call(_router(prov))
    assert prov.calls == 1  # raised immediately, no retry


@pytest.mark.asyncio
async def test_gives_up_after_max_retries():
    prov = _FakeProvider([APIError("e", request=_req(), body=None)] * 10)
    with pytest.raises(APIError):
        await _call(_router(prov, max_retries=2))
    assert prov.calls == 3  # initial + 2 retries


@pytest.mark.asyncio
async def test_router_hands_the_callers_timezone_to_the_provider():
    seen: dict = {}

    class _Recording:
        async def complete(self, **kwargs):
            seen.update(kwargs)
            return [{"type": "text", "text": "ok"}]

    await _router(_Recording()).complete(  # type: ignore[arg-type]
        provider_id=uuid.uuid4(), messages=[], system="", tools=[], temperature=0.0,
        model="m", output_schema=None, run_id=uuid.uuid4(), node_id="n",
        timezone="America/Bogota",
    )
    assert seen["timezone"] == "America/Bogota"


@pytest.mark.asyncio
async def test_router_hands_the_agents_reasoning_effort_to_the_provider():
    seen: dict = {}

    class _Recording:
        async def complete(self, **kwargs):
            seen.update(kwargs)
            return [{"type": "text", "text": "ok"}]

    await _router(_Recording()).complete(  # type: ignore[arg-type]
        provider_id=uuid.uuid4(), messages=[], system="", tools=[], temperature=0.0,
        model="m", output_schema=None, run_id=uuid.uuid4(), node_id="n",
        reasoning_effort="high",
    )
    assert seen["reasoning_effort"] == "high"


def _anthropic_status(status: int) -> Exception:
    import anthropic
    import httpx2

    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.test"))
    return anthropic.APIStatusError("e", response=response, body=None)


@pytest.mark.asyncio
async def test_retries_anthropic_overloaded_and_bare_stream_errors():
    import anthropic
    import httpx2

    bare = anthropic.APIError("overloaded", httpx2.Request("POST", "https://api.test"), body=None)
    prov = _FakeProvider([_anthropic_status(529), bare, None])
    assert await _call(_router(prov)) == [{"type": "text", "text": "ok"}]
    assert prov.calls == 3


@pytest.mark.asyncio
async def test_does_not_retry_anthropic_4xx():
    import anthropic

    prov = _FakeProvider([_anthropic_status(400), None])
    with pytest.raises(anthropic.APIStatusError):
        await _call(_router(prov))
    assert prov.calls == 1


def test_router_builds_the_anthropic_provider_for_its_kind():
    from types import SimpleNamespace

    from luna_core.llm.providers.anthropic import AnthropicProvider

    row = SimpleNamespace(
        kind="anthropic", base_url="https://api.anthropic.com", chat_url=None,
        api_key_encrypted=None,
    )
    built = LLMRouter(redis=None, session_factory=None)._build_provider(row)  # type: ignore[arg-type]
    assert isinstance(built, AnthropicProvider)


@pytest.mark.asyncio
async def test_fast_model_asks_the_provider_when_the_kind_has_none():
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    rows = {
        "cli": SimpleNamespace(kind="claude_cli"),
        "api": SimpleNamespace(kind="anthropic"),
    }

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(get=lambda _model, pid: _async(rows[pid]))

    async def _async(value):
        return value

    class _Api:
        async def fast_model(self):
            return "listed-fast-model"

    router = LLMRouter(redis=None, session_factory=session)

    async def _resolve(_pid):
        return _Api()

    router.resolve_chat_provider = _resolve  # type: ignore[assignment]
    assert await router.fast_model("cli") == "haiku"  # type: ignore[arg-type]
    assert await router.fast_model("api") == "listed-fast-model"  # type: ignore[arg-type]


# --- fallback provider ------------------------------------------------------
class _ModelRecorder(_FakeProvider):
    def __init__(self, script: list) -> None:
        super().__init__(script)
        self.models: list[str] = []

    async def complete(self, **kwargs):
        self.models.append(kwargs["model"])
        return await super().complete(**kwargs)


def _router_with_fallback(primary, backup, *, prefix: str = "openai/", max_retries: int = 1):
    r = _router(primary, max_retries=max_retries)
    primary_id, backup_id = uuid.uuid4(), uuid.uuid4()
    by_id = {primary_id: primary, backup_id: backup}

    async def _resolve(pid):
        return by_id[pid]

    async def _fallback(pid):
        return (backup_id, prefix) if pid == primary_id else None

    r.resolve_chat_provider = _resolve  # type: ignore[assignment]
    r._fallback = _fallback  # type: ignore[assignment]
    return r, primary_id


async def _call_on(router: LLMRouter, provider_id):
    return await router.complete(
        provider_id=provider_id, messages=[], system="", tools=[], temperature=0.0,
        model="gpt-5.6-luna", output_schema=None, run_id=uuid.uuid4(), node_id="n",
    )


@pytest.mark.asyncio
async def test_retries_spent_hand_the_turn_to_the_fallback_with_its_model_prefix():
    bare = APIError("Rate limit reached", request=_req(), body=None)
    primary = _ModelRecorder([bare, bare])
    backup = _ModelRecorder([None])
    router, pid = _router_with_fallback(primary, backup)
    assert await _call_on(router, pid) == [{"type": "text", "text": "ok"}]
    assert primary.calls == 2 and backup.models == ["openai/gpt-5.6-luna"]


@pytest.mark.asyncio
async def test_a_client_error_also_goes_to_the_fallback():
    bad = BadRequestError("tools with reasoning_effort", response=_resp(400), body=None)
    primary, backup = _ModelRecorder([bad]), _ModelRecorder([None])
    router, pid = _router_with_fallback(primary, backup)
    assert await _call_on(router, pid) == [{"type": "text", "text": "ok"}]
    assert primary.calls == 1 and backup.calls == 1


@pytest.mark.asyncio
async def test_an_abort_is_never_handed_to_the_fallback():
    from luna_core.llm.base import AbortSignalError

    primary, backup = _ModelRecorder([AbortSignalError(uuid.uuid4(), "n")]), _ModelRecorder([None])
    router, pid = _router_with_fallback(primary, backup)
    with pytest.raises(AbortSignalError):
        await _call_on(router, pid)
    assert backup.calls == 0


@pytest.mark.asyncio
async def test_without_a_fallback_the_error_reaches_the_caller():
    bad = BadRequestError("nope", response=_resp(400), body=None)
    prov = _ModelRecorder([bad])
    router = _router(prov)

    async def _none(_pid):
        return None

    router._fallback = _none  # type: ignore[assignment]
    with pytest.raises(BadRequestError):
        await _call(router)
