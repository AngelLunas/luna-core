"""Per-provider routing, rate limiting, and retries.

Providers are stored in the database (`core.llm_providers`) — the router
opens a short-lived session per call to resolve the row, caches the built
provider (by the row's ``kind``) keyed by `(provider_id, updated_at)`, and rebuilds on
the first call after any provider edit. Embeddings live on a dedicated
env-configured provider since most installs use a single embedding model.

Aborts are NEVER retried — they propagate as-is.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import TYPE_CHECKING, Any

import anthropic
import openai
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from luna_core.core.config import settings
from luna_core.core.rate_limit import check_rate_limit
from luna_core.llm.base import (
    AbortSignalError,
    BaseLLMProvider,
    LLMRateLimitError,
    LLMStreamStalled,
    ToolDefinition,
)
from luna_core.llm.context import ContextPolicy
from luna_core.llm.kinds import PROVIDER_KINDS
from luna_core.llm.providers.generic import GenericProvider
from luna_core.models.llm_provider import LLMProvider
from luna_core.services.llm_provider import get_decrypted_api_key

if TYPE_CHECKING:
    from luna_core.engine.streaming import IOFactory

logger = logging.getLogger(__name__)


SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


def _normalize_chat_base_url(url: str) -> str:
    """Coerce a user-supplied chat URL into the prefix the OpenAI SDK expects.

    The SDK takes a `base_url` and appends `/chat/completions` itself, so if
    the user pasted the full chat-completions URL we strip that trailing
    segment. Anything else is returned untouched.
    """
    stripped = url.rstrip("/")
    suffix = "/chat/completions"
    if stripped.endswith(suffix):
        return stripped[: -len(suffix)]
    return url


def _transient_status(exc: Exception) -> tuple[bool, int | None]:
    """Whether a provider SDK error is worth retrying, and its HTTP status.

    Transient: a 5xx (Anthropic's 529 "overloaded" included), a connection or
    timeout, or an error object the provider streams *inside* a 200 response,
    which the SDKs surface as a bare API error with no status. 4xx client
    errors are not — they won't fix on retry."""
    if not isinstance(exc, (openai.APIError, anthropic.APIError)):
        return False, None
    status = getattr(exc, "status_code", None)
    return status is None or status >= 500, status


class LLMRouter:
    """Resolves dynamic LLM providers, applies rate limiting, retries on 429."""

    def __init__(
        self,
        *,
        redis: Redis,
        session_factory: SessionFactory,
        embedding_provider: BaseLLMProvider | None = None,
        rate_limit_rpm: int | None = None,
        max_retries: int | None = None,
    ):
        self._redis = redis
        self._session_factory = session_factory
        self._embedding_provider = embedding_provider
        self._rpm = rate_limit_rpm or settings.llm_rate_limit_rpm
        self._max_retries = (
            max_retries if max_retries is not None else settings.llm_max_retries
        )
        # Cache of built chat providers keyed by provider_id. Each entry
        # carries the row's `updated_at` so the first call after any edit
        # detects the staleness and rebuilds with the new credentials/URLs.
        self._chat_cache: dict[uuid.UUID, tuple[datetime, BaseLLMProvider]] = {}

    async def resolve_chat_provider(
        self, provider_id: uuid.UUID
    ) -> BaseLLMProvider:
        async with self._session_factory() as db:
            row = await db.get(LLMProvider, provider_id)
            if row is None:
                raise KeyError(f"no llm provider {provider_id}")
            if not row.is_active:
                raise KeyError(f"llm provider {provider_id} is inactive")

            cached = self._chat_cache.get(provider_id)
            if cached is not None and cached[0] == row.updated_at:
                return cached[1]

            provider = self._build_provider(row)
            self._chat_cache[provider_id] = (row.updated_at, provider)
            return provider

    async def fast_model(self, provider_id: uuid.UUID) -> str | None:
        """A cheap, fast model this provider can run, for side calls that need
        an answer, not depth (a routing classifier, a title): the kind's fixed
        one when it has one, else whatever the provider itself names (an API
        provider asks its models listing). None → the host picks."""
        async with self._session_factory() as db:
            row = await db.get(LLMProvider, provider_id)
        if row is None:
            return None
        spec = PROVIDER_KINDS.get(row.kind)
        if spec is not None and spec.fast_model:
            return spec.fast_model
        ask = getattr(await self.resolve_chat_provider(provider_id), "fast_model", None)
        return await ask() if callable(ask) else None

    def _build_provider(self, row: LLMProvider) -> BaseLLMProvider:
        if row.kind == "claude_cli":
            # Local Claude Code binary on subscription auth. base_url holds
            # the binary path ("claude" resolves via PATH); no API key.
            from luna_core.llm.providers.claude_cli import ClaudeCLIProvider

            return ClaudeCLIProvider(binary_path=row.base_url)
        api_key = get_decrypted_api_key(row)
        if row.kind == "anthropic":
            from luna_core.llm.providers.anthropic import AnthropicProvider

            return AnthropicProvider(api_key=api_key, base_url=row.base_url)
        base_url_for_sdk = _normalize_chat_base_url(row.chat_url or row.base_url)
        # Embeddings on chat providers are unused — `embed()` always goes
        # through `self._embedding_provider` — but GenericProvider always
        # builds an embedding client, so we feed it the env defaults to
        # keep the constructor happy.
        return GenericProvider(
            api_key=api_key or "missing",
            base_url=base_url_for_sdk,
        )

    async def complete(
        self,
        *,
        provider_id: uuid.UUID,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        temperature: float,
        model: str,
        output_schema: dict[str, Any] | None,
        run_id: uuid.UUID,
        node_id: str,
        make_io: IOFactory | None = None,
        image_resolver: Callable[[str], Any] | None = None,
        builtin_tools: list[str] | None = None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> list[dict[str, Any]]:
        """One turn on ``provider_id``, with its retries; when it still fails and
        ``settings.llm_fallbacks`` names a fallback for that provider, the same
        turn once more on the fallback, its model id prefixed as configured.
        An abort is never handed over. A failure after text already streamed
        leaves that partial message saved beside the fallback's full answer."""
        kwargs: dict[str, Any] = dict(
            messages=messages, system=system, tools=tools, temperature=temperature,
            output_schema=output_schema, run_id=run_id, node_id=node_id, make_io=make_io,
            image_resolver=image_resolver, builtin_tools=builtin_tools, timezone=timezone,
            reasoning_effort=reasoning_effort, context_policy=context_policy,
        )
        try:
            return await self._complete_on(provider_id=provider_id, model=model, **kwargs)
        except AbortSignalError:
            raise
        except Exception as exc:
            fallback = await self._fallback(provider_id)
            if fallback is None:
                raise
            fallback_id, prefix = fallback
            logger.warning(
                "provider %s failed the turn (%s: %s); handing it to fallback %s",
                provider_id, type(exc).__name__, str(exc)[:300], fallback_id,
            )
            return await self._complete_on(provider_id=fallback_id, model=f"{prefix}{model}", **kwargs)

    async def _fallback(self, provider_id: uuid.UUID) -> tuple[uuid.UUID, str] | None:
        """The active fallback provider configured for ``provider_id``'s row, and
        the prefix its model ids take; None when there is none."""
        if not settings.llm_fallbacks:
            return None
        try:
            table = json.loads(settings.llm_fallbacks)
        except ValueError:
            logger.warning("llm_fallbacks is not valid JSON; no fallback")
            return None
        async with self._session_factory() as db:
            row = await db.get(LLMProvider, provider_id)
            entry = table.get(row.name) if row is not None else None
            if not entry or not entry.get("provider"):
                return None
            target = (await db.execute(
                select(LLMProvider).where(LLMProvider.name == entry["provider"], LLMProvider.is_active.is_(True))
            )).scalars().first()
        if target is None or target.id == provider_id:
            return None
        return target.id, entry.get("model_prefix", "")

    async def _complete_on(
        self,
        *,
        provider_id: uuid.UUID,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        temperature: float,
        model: str,
        output_schema: dict[str, Any] | None,
        run_id: uuid.UUID,
        node_id: str,
        make_io: IOFactory | None = None,
        image_resolver: Callable[[str], Any] | None = None,
        builtin_tools: list[str] | None = None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> list[dict[str, Any]]:
        # Passed on only when set: a provider that predates context policies
        # (or a test double) keeps its signature.
        extra: dict[str, Any] = {"context_policy": context_policy} if context_policy else {}
        attempt = 0
        stalls = 0
        last_exc: Exception | None = None
        while attempt <= self._max_retries:
            impl = await self.resolve_chat_provider(provider_id)
            await self._enforce_rate_limit(provider_id, run_id)
            try:
                return await impl.complete(
                    messages=messages,
                    system=system,
                    tools=tools,
                    temperature=temperature,
                    model=model,
                    output_schema=output_schema,
                    run_id=run_id,
                    node_id=node_id,
                    redis=self._redis,
                    make_io=make_io,
                    image_resolver=image_resolver,
                    builtin_tools=builtin_tools,
                    timezone=timezone,
                    reasoning_effort=reasoning_effort,
                    **extra,
                )
            except AbortSignalError:
                raise
            except LLMStreamStalled as exc:
                # Once more here — a stall is usually one stream's — and then
                # the fallback: a provider that stalls twice is having a bad
                # moment, and every try costs the user a whole idle wait.
                stalls += 1
                if stalls > 1:
                    raise
                logger.warning("provider %s stalled (%s); trying the turn once more", provider_id, exc)
            except LLMRateLimitError as exc:
                last_exc = exc
                attempt += 1
                if attempt > self._max_retries:
                    break
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "rate-limited by provider %s (attempt %d/%d); sleeping %.2fs",
                    provider_id,
                    attempt,
                    self._max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
            except Exception as exc:
                transient, status = _transient_status(exc)
                if not transient:
                    raise
                last_exc = exc
                attempt += 1
                if attempt > self._max_retries:
                    break
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "transient LLM error from provider %s (status=%s, attempt %d/%d); "
                    "sleeping %.2fs",
                    provider_id,
                    status,
                    attempt,
                    self._max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    async def compact(
        self,
        *,
        provider_id: uuid.UUID,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        model: str,
        run_id: uuid.UUID,
        image_resolver: Callable[[str], Any] | None = None,
        builtin_tools: list[str] | None = None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
        instructions: str | None = None,
    ) -> dict[str, Any] | None:
        """One provider-side compaction of ``messages`` — the native summary
        block — or ``None`` when the provider has none or it failed. Never
        raises (aborts aside): a conversation that could not compact still
        answers, at full length."""
        impl = await self.resolve_chat_provider(provider_id)
        compact = getattr(impl, "compact", None)
        if compact is None:
            return None
        await self._enforce_rate_limit(provider_id, run_id)
        try:
            return await compact(
                messages=messages, system=system, tools=tools, model=model, run_id=run_id,
                image_resolver=image_resolver, builtin_tools=builtin_tools,
                timezone=timezone, reasoning_effort=reasoning_effort, instructions=instructions,
            )
        except AbortSignalError:
            raise
        except Exception:
            logger.exception("compaction failed — provider %s scope %s", provider_id, run_id)
            return None

    async def count_prompt(
        self,
        *,
        provider_id: uuid.UUID,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        model: str,
        image_resolver: Callable[[str], Any] | None = None,
        builtin_tools: list[str] | None = None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> int | None:
        """The input tokens a call over ``messages`` would send, counted by
        the provider without running it — or ``None`` when the provider can't
        count or the count failed. Never raises (aborts aside)."""
        impl = await self.resolve_chat_provider(provider_id)
        count = getattr(impl, "count_prompt", None)
        if count is None:
            return None
        try:
            return await count(
                messages=messages, system=system, tools=tools, model=model,
                image_resolver=image_resolver, builtin_tools=builtin_tools,
                timezone=timezone, reasoning_effort=reasoning_effort,
                context_policy=context_policy,
            )
        except AbortSignalError:
            raise
        except Exception:
            logger.warning("prompt count failed — provider %s", provider_id, exc_info=True)
            return None

    async def embed(self, text: str) -> list[float]:
        if self._embedding_provider is None:
            raise RuntimeError(
                "LLMRouter has no embedding provider configured; "
                "pass `embedding_provider=` when constructing the router."
            )
        return await self._embedding_provider.embed(text)

    # --------------------------------------------------------------- internals
    async def _enforce_rate_limit(
        self, provider_id: uuid.UUID, run_id: uuid.UUID
    ) -> None:
        key = f"llm_ratelimit:{provider_id}"
        result = await check_rate_limit(
            self._redis,
            key,
            limit=self._rpm,
            window_seconds=settings.llm_rate_limit_window_seconds,
        )
        if result.allowed:
            return
        wait_for = max(
            1, min(result.retry_after, settings.llm_rate_limit_window_seconds)
        )
        logger.info(
            "LLM rate limit hit for provider %s (run %s); waiting %ds",
            provider_id,
            run_id,
            wait_for,
        )
        await asyncio.sleep(wait_for)

    def _backoff_delay(self, attempt: int) -> float:
        base = settings.llm_retry_base_delay_seconds
        return base * (2 ** (attempt - 1)) + random.uniform(0, base)


__all__ = ["LLMRouter"]
