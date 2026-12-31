"""OpenAI-compatible streaming provider.

One implementation that drives any OpenAI-compatible chat-completions API
(OpenAI, Kimi/Moonshot, vLLM, LM Studio, Ollama's `/v1/chat/completions`).

Streaming flow:
  1. Open the SDK stream.
  2. For every chunk: check Redis `abort:{run_id}`. If set, persist whatever
     content accumulated as `AgentMessage(is_partial=True)` and raise
     AbortSignalError.
  3. Append the chunk's delta to Redis `stream:{run_id}:{node_id}` (LIST RPUSH
     for low-overhead resume) AND publish it on the run's pub/sub channel so
     WebSocket clients see tokens live.
  4. When the stream finishes, parse all accumulated chunks into canonical
     content blocks (`thinking`, `text`, `tool_use`), persist a single
     `AgentMessage(is_partial=False)` with the full content + extracted
     thinking string, and clean up the stream key.
  5. On any other exception during streaming, save whatever was accumulated as
     partial and re-raise.

Embeddings hit a separately-configured OpenAI-compatible `/v1/embeddings`
endpoint (defaults to a local text-embeddings-inference container serving
BAAI/bge-m3).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Any

from openai import APITimeoutError, AsyncOpenAI, RateLimitError
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from luna_core.core.config import settings
from luna_core.core.nul import without_nul
from luna_core.engine.emitter import EventEmitter, publish_run_event
from luna_core.llm.base import (
    SYSTEM_CONTEXT_SPLIT,
    NO_REASONING,
    AbortSignalError,
    LLMRateLimitError,
    LLMStreamStalled,
    ToolDefinition,
    abort_key,
    call_max_seconds,
    delta_event_id,
    inflight_meta_key,
    key_sorted,
    stream_key,
)
from luna_core.llm.providers._turn import (
    _LABELED_KINDS,
    ImageResolver,
    StreamingTurnProvider,
    _context_as_text,
    _MediaLabels,
    _media_note,
    _tool_images,
    compaction_text,
)
from luna_core.llm.context import ContextPolicy, compaction_block
from luna_core.llm.stop import ticking
from luna_core.llm.tool_progress import ToolWriting
from luna_core.models.event import AgentMessageRole, RunEventType
from luna_core.services.usage import record_embedding_usage, record_usage, usage_scope

if TYPE_CHECKING:
    from luna_core.engine.streaming import IOFactory

logger = logging.getLogger(__name__)

def _tools_to_openai(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
            },
        }
        for tool in tools
    ]


def _canonical_to_openai_messages(
    messages: list[dict[str, Any]],
    system: str,
    image_urls: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Translate canonical conversation history into OpenAI chat-completions
    `messages` array. Each canonical message is either:
      {"role": "user", "content": [<blocks>]}
      {"role": "assistant", "content": [<blocks>]}
      {"role": "system", "content": "..."} (rare — system is normally a param)

    ``image_urls`` maps ``media_id`` → a renderable URL (typically a ``data:``
    base64 URL). When supplied and an attached image resolves, that user turn is
    emitted as an OpenAI multimodal ``content`` parts list (text + ``image_url``)
    so a vision model sees the pixels.

    Every attached image is numbered ``img-N`` in order of appearance across the
    conversation's user turns — the same order a host derives from its stored
    messages — so tools can resolve the label back to the media row. The note is
    ``[image attached: img-N (shown below)]`` for a rendered image and
    ``[image attached: img-N]`` for one the model can't see (text model, or an
    unresolved media). Raw media UUIDs are never shown: models copy them with
    hallucinated digits.
    """
    result: list[dict[str, Any]] = []
    if system:
        result.append({"role": "system", "content": system})

    labels = _MediaLabels(messages)  # img-N / vid-N, conversation-wide, by appearance
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", [])
        compaction = compaction_block(msg)
        if compaction is not None:
            # Another provider's signed summary: only its text crosses over.
            result.append({"role": "user", "content": compaction_text(compaction)})
            continue
        if role == "user":
            content = [_context_as_text(b) for b in content]
            tool_results = [b for b in content if b.get("type") == "tool_result"]
            text_blocks = [b for b in content if b.get("type") == "text"]
            media_blocks = [b for b in content if b.get("type") in _LABELED_KINDS]
            if tool_results:
                # A tool message carries text only: its pictures follow all the
                # results, as a user message of their own.
                handed: list[dict[str, Any]] = []
                for block in tool_results:
                    payload = block.get("content")
                    if not isinstance(payload, str):
                        payload = json.dumps(payload)
                    for note, url in _tool_images(block, image_urls):
                        if url:
                            handed.append({"type": "text", "text": note})
                            handed.append({"type": "image_url", "image_url": {"url": url}})
                        else:
                            payload = f"{payload}\n{note}"
                    result.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": payload,
                        }
                    )
                if handed:
                    result.append({"role": "user", "content": handed})
            if text_blocks or media_blocks:
                labeled: list[tuple[str, str, str | None]] = []
                for b in media_blocks:
                    kind = b["type"]
                    labeled.append(
                        (
                            kind,
                            labels.next(kind),
                            (image_urls or {}).get(str(b.get("media_id"))),
                        )
                    )
                rendered_urls = [url for _kind, _label, url in labeled if url]
                joined_text = "\n".join(
                    b.get("text", "") for b in text_blocks if b.get("text")
                )
                if rendered_urls:
                    # Vision path: emit a multimodal content parts list. Every
                    # image keeps its label note; one we could NOT resolve
                    # rides as a plain note (no pixels).
                    note = "\n".join(
                        _media_note(kind, label, bool(url)) for kind, label, url in labeled
                    )
                    full_text = "\n".join(t for t in (joined_text, note) if t)
                    parts: list[dict[str, Any]] = []
                    if full_text:
                        parts.append({"type": "text", "text": full_text})
                    for url in rendered_urls:
                        parts.append(
                            {"type": "image_url", "image_url": {"url": url}}
                        )
                    result.append({"role": "user", "content": parts})
                else:
                    # Text path: render each attached media as its label note
                    # so the model knows a photo is present and can reference
                    # it by label in a tool call.
                    notes = [_media_note(kind, label, False) for kind, label, _url in labeled]
                    text = "\n".join(
                        p for p in [joined_text, *notes] if p
                    )
                    if text:
                        result.append({"role": "user", "content": text})
        elif role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": block.get("id"),
                            "type": "function",
                            "function": {
                                "name": block.get("name"),
                                "arguments": json.dumps(key_sorted(block.get("input", {}))),
                            },
                        }
                    )
                # `thinking` blocks are dropped from the wire payload.
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            result.append(entry)
        elif role == "system":
            text = ""
            if isinstance(content, list):
                text = "\n".join(
                    b.get("text", "") for b in content if b.get("type") == "text"
                )
            elif isinstance(content, str):
                text = content
            if text:
                result.append({"role": "system", "content": text})
    return result


# --- Responses API (OpenAI) — used when an agent enables built-in tools ------
# The Responses API runs built-in tools (web_search, …) server-side within one
# request, while still letting the model call our own function tools. Its wire
# shape differs from chat-completions: `instructions` (system), `input` (a list of
# message + function_call/function_call_output items), flattened function tools,
# and an `output` list of typed items. We translate to/from the same canonical
# blocks the rest of the engine uses, so AgentRunner is unchanged.


# Builtin tool names the Responses API executes server-side. An agent's
# builtin list is shared across providers (the Claude CLI adds e.g.
# web_fetch), so anything else is dropped here rather than sent upstream,
# where it would 400 the whole turn.
_RESPONSES_BUILTIN_TOOLS = frozenset(
    {"web_search", "web_search_preview", "file_search", "code_interpreter",
     "image_generation"}
)


def _responses_builtins(builtin_tools: list[str] | None) -> list[str]:
    """The subset of an agent's builtin tools the Responses API can run."""
    kept: list[str] = []
    for name in builtin_tools or []:
        if name in _RESPONSES_BUILTIN_TOOLS:
            if name not in kept:
                kept.append(name)
        else:
            logger.warning(
                "responses provider: ignoring builtin tool %r (not a Responses "
                "API tool)", name,
            )
    return kept


# Builtins that resolve "today" and local results against a location.
_LOCATED_BUILTINS = frozenset({"web_search", "web_search_preview"})


async def _watched(stream: Any, *, idle_s: float | None = None, total_s: float | None = None) -> Any:
    """``stream``'s events, ended with ``LLMStreamStalled`` when none comes for
    ``idle_s`` or the stream runs past ``total_s``. A server's keep-alive pings
    are swallowed by the SDK and never come out as events, so they cannot hold
    this off — they do hold off the SDK's own read timeout, forever."""
    idle_s = settings.llm_stream_idle_seconds if idle_s is None else idle_s
    if total_s is None:
        total_s = call_max_seconds() or settings.llm_call_max_seconds
    events = stream.__aiter__()
    started = time.monotonic()
    while True:
        left = total_s - (time.monotonic() - started)
        wait = min(idle_s, left)
        try:
            if wait <= 0:
                raise TimeoutError
            event = await asyncio.wait_for(events.__anext__(), timeout=wait)
        except StopAsyncIteration:
            return
        except TimeoutError:
            close = getattr(stream, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:  # noqa: BLE001 — the stall is what matters
                    pass
            quiet = "no end" if left <= idle_s else "no event"
            raise LLMStreamStalled(
                f"stream stalled: {quiet} after {time.monotonic() - started:.0f}s"
            ) from None
        yield event


def _tools_to_responses(
    tools: list[ToolDefinition],
    builtin_tools: list[str] | None,
    timezone: str | None = None,
) -> list[dict[str, Any]]:
    """Our tools as Responses tools, every schema in full. A grant's
    ``deferred`` mark is for the Anthropic path: OpenAI's tool search left
    gpt-5.6 unable to call a function it had loaded a few messages back, and
    with the prompt cache the full set costs no more."""
    out: list[dict[str, Any]] = []
    for name in builtin_tools or []:
        builtin: dict[str, Any] = {"type": name}
        # A search asked about "this week" answers for the user's week, not
        # the server's.
        if timezone and name in _LOCATED_BUILTINS:
            builtin["user_location"] = {"type": "approximate", "timezone": timezone}
        out.append(builtin)
    for tool in tools:
        out.append(
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
                # Responses defaults function tools to strict, which makes every
                # field required: the model then fills each optional one with a
                # stand-in (0, "", []) the tool reads as a value it was given.
                "strict": False,
            }
        )
    return out


def _canonical_to_responses_input(
    messages: list[dict[str, Any]],
    image_urls: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Canonical history → Responses ``input`` items. tool_use/tool_result become
    top-level ``function_call`` / ``function_call_output`` items (the API tolerates
    a historical call for a tool not in the current set, so no special-casing).

    Attached images carry the same ``img-N`` labels as the chat-completions
    translation (numbered in order of appearance across user turns): a rendered
    image gets an ``[image attached: img-N (shown below)]`` note ahead of its
    ``input_image`` part; an unresolved one rides as ``[image attached: img-N]``.
    """
    items: list[dict[str, Any]] = []
    labels = _MediaLabels(messages)  # img-N / vid-N, conversation-wide, by appearance
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", []) or []
        compaction = compaction_block(msg)
        if compaction is not None:
            items.append({"role": "user", "content": [{"type": "input_text", "text": compaction_text(compaction)}]})
            continue
        if role == "user":
            content = [_context_as_text(b) for b in content]
            for b in content:
                if b.get("type") == "tool_result":
                    payload = b.get("content")
                    if not isinstance(payload, str):
                        payload = json.dumps(payload, default=str)
                    shown = _tool_images(b, image_urls)
                    if any(url for _note, url in shown):
                        payload = [{"type": "input_text", "text": payload}]
                        for note, url in shown:
                            payload.append({"type": "input_text", "text": note})
                            if url:
                                payload.append({"type": "input_image", "image_url": url})
                    elif shown:
                        payload = "\n".join([payload, *(note for note, _url in shown)])
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": b.get("tool_use_id"),
                            "output": payload,
                        }
                    )
            parts: list[dict[str, Any]] = []
            for b in content:
                if b.get("type") == "text" and b.get("text"):
                    parts.append({"type": "input_text", "text": b["text"]})
                elif b.get("type") in _LABELED_KINDS:
                    kind = b["type"]
                    label = labels.next(kind)
                    url = (image_urls or {}).get(str(b.get("media_id")))
                    if url:
                        parts.append(
                            {"type": "input_text", "text": _media_note(kind, label, True)}
                        )
                        parts.append({"type": "input_image", "image_url": url})
                    else:
                        parts.append(
                            {"type": "input_text", "text": _media_note(kind, label, False)}
                        )
            if parts:
                items.append({"role": "user", "content": parts})
        elif role == "assistant":
            # In the order the model wrote them. A text keeps its `phase`
            # (commentary before a tool call, final_answer at the end): without
            # it a gpt-5.x model reads its own preamble as never answered and
            # writes the whole reply again after the tools.
            for b in content:
                kind = b.get("type")
                if kind == "text" and b.get("text"):
                    message: dict[str, Any] = {"type": "message", "role": "assistant", "content": b["text"]}
                    if b.get("phase"):
                        message["phase"] = b["phase"]
                    items.append(message)
                elif kind == "tool_use":
                    call: dict[str, Any] = {
                        "type": "function_call",
                        "call_id": b.get("id"),
                        "name": b.get("name"),
                        "arguments": json.dumps(key_sorted(b.get("input", {})), default=str),
                    }
                    items.append(call)
        elif role == "system":
            text = content if isinstance(content, str) else "\n".join(
                b.get("text", "") for b in content if b.get("type") == "text"
            )
            if text:
                items.append({"role": "user", "content": text})
    return items


# OpenAI's web search tags every link it cites with this tracking parameter.
_UTM_OPENAI = re.compile(r"([?&])utm_source=openai(&?)")


def _drop_utm(m: re.Match[str]) -> str:
    # «?utm…&b» keeps «?b»; «?utm…» alone or «&utm…» goes; «&utm…&b» keeps «&b».
    return m.group(1) if m.group(2) else ""


def _untracked(url: str) -> str:
    return _UTM_OPENAI.sub(_drop_utm, url)


# A citation mark the model writes in its own text when it means to cite a
# search result — «\ue200cite\ue202turn2search0\ue201», private-use characters
# around a reference only the provider can resolve. The user read it as
# «citeturn2search0»; it is dropped, the links stay.
_CITE_OPEN, _CITE_CLOSE = "\ue200", "\ue201"
_CITE_MARK = re.compile("\ue200[^\ue201]*\ue201|[\ue200-\ue2ff]")


def _uncited(text: str) -> str:
    return _CITE_MARK.sub("", text)


class _CiteFilter:
    """The same marks taken out of a stream, where one may arrive split across
    deltas: text from an opening mark is held until its close."""

    def __init__(self) -> None:
        self._held = ""

    def feed(self, delta: str) -> str:
        text = self._held + delta
        self._held = ""
        start = text.rfind(_CITE_OPEN)
        if start != -1 and _CITE_CLOSE not in text[start:]:
            text, self._held = text[:start], text[start:]
        return _uncited(text)


def _responses_output_to_blocks(
    response: Any,
) -> tuple[list[dict[str, Any]], str | None]:
    """Responses ``output`` items → canonical blocks (+ extracted thinking text).
    ``web_search_call`` items are kept as ``web_search_call`` blocks (in place, so
    the search renders in the order it ran) carrying the queries the model issued;
    their textual results are also folded into the model's message (url citations).
    Other server-side tool items are dropped."""
    blocks: list[dict[str, Any]] = []
    thinking_text: str | None = None
    for item in getattr(response, "output", None) or []:
        itype = getattr(item, "type", None)
        if itype == "reasoning":
            summary = getattr(item, "summary", None) or []
            text = " ".join(getattr(s, "text", "") for s in summary).strip()
            if text:
                thinking_text = text
                blocks.append({"type": "thinking", "thinking": text})
        elif itype == "message":
            parts = getattr(item, "content", None) or []
            text = "".join(
                getattr(p, "text", "")
                for p in parts
                if getattr(p, "type", "") == "output_text"
            )
            urls: list[str] = []
            for p in parts:
                for ann in getattr(p, "annotations", None) or []:
                    if getattr(ann, "type", "") == "url_citation":
                        url = _untracked(getattr(ann, "url", None) or "")
                        if url and url not in urls:
                            urls.append(url)
            if text:
                text = _uncited(_UTM_OPENAI.sub(_drop_utm, text))
                # The model cites inline; a source it did not link goes at the
                # end as a bare link — no label word, the reply's language is
                # the model's, not ours.
                missing = [u for u in urls if u not in text]
                if missing:
                    text = f"{text}\n\n" + "\n".join(f"- <{u}>" for u in missing)
                block: dict[str, Any] = {"type": "text", "text": text}
                phase = getattr(item, "phase", None)
                if phase:
                    block["phase"] = phase
                blocks.append(block)
        elif itype == "function_call":
            raw = getattr(item, "arguments", "") or "{}"
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {"_raw": raw}
            use: dict[str, Any] = {
                "type": "tool_use",
                "id": getattr(item, "call_id", None) or getattr(item, "id", None),
                "name": getattr(item, "name", ""),
                "input": parsed,
            }
            blocks.append(use)
        elif itype == "web_search_call":
            action = getattr(item, "action", None)
            queries: list[str] = []
            for q in [getattr(action, "query", None)] + list(
                getattr(action, "queries", None) or []
            ):
                if isinstance(q, str) and q.strip() and q not in queries:
                    queries.append(q.strip())
            blocks.append(
                {
                    "type": "web_search_call",
                    "id": getattr(item, "id", None),
                    "queries": queries,
                }
            )
    return without_nul(blocks), thinking_text


class _ResponsesUsage:
    """Adapt Responses usage (input/output_tokens) to the chat-shaped fields
    ``record_usage`` reads (prompt/completion_tokens + cached details)."""

    def __init__(self, usage: Any) -> None:
        self.prompt_tokens = getattr(usage, "input_tokens", 0)
        self.completion_tokens = getattr(usage, "output_tokens", 0)
        self.total_tokens = getattr(usage, "total_tokens", 0)
        details = getattr(usage, "input_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) if details else None
        # Tokens written to the cache, billed above plain input; the SDK may
        # not model the field yet, so it is read from the extras too.
        written = getattr(details, "cache_write_tokens", None) if details else None
        if written is None and details is not None:
            written = (getattr(details, "model_extra", None) or {}).get("cache_write_tokens")
        self.prompt_tokens_details = type(
            "_D", (), {"cached_tokens": cached, "cache_write_tokens": written}
        )()


class _StreamAccumulator:
    """Aggregates streaming chunks into canonical content blocks."""

    def __init__(self) -> None:
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        # tool_calls keyed by index → {"id", "name", "arguments_text"}
        self.tool_calls: dict[int, dict[str, Any]] = {}

    def add_text(self, text: str) -> None:
        if text:
            self.text_parts.append(text)

    def add_thinking(self, text: str) -> None:
        if text:
            self.thinking_parts.append(text)

    def add_tool_call_delta(self, delta_tool_calls: list[Any]) -> None:
        for tc in delta_tool_calls:
            index = getattr(tc, "index", 0)
            slot = self.tool_calls.setdefault(
                index, {"id": None, "name": "", "arguments_text": ""}
            )
            if getattr(tc, "id", None):
                slot["id"] = tc.id
            fn = getattr(tc, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    slot["name"] = fn.name
                if getattr(fn, "arguments", None):
                    slot["arguments_text"] += fn.arguments

    def to_canonical(self) -> tuple[list[dict[str, Any]], str | None]:
        blocks: list[dict[str, Any]] = []
        thinking_text = "".join(self.thinking_parts).strip() or None
        if thinking_text:
            blocks.append({"type": "thinking", "thinking": thinking_text})
        text = "".join(self.text_parts)
        if text:
            blocks.append({"type": "text", "text": text})
        for index in sorted(self.tool_calls):
            slot = self.tool_calls[index]
            args_raw = slot.get("arguments_text") or ""
            try:
                args = json.loads(args_raw) if args_raw else {}
            except json.JSONDecodeError:
                args = {"_raw": args_raw}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": slot.get("id") or f"tc_{index}",
                    "name": slot.get("name") or "",
                    "input": args,
                }
            )
        return without_nul(blocks), thinking_text


def _extract_thinking_from_choice_delta(delta: Any) -> str | None:
    """Some OpenAI-compatible providers (notably Kimi/Moonshot) expose a
    `reasoning` or `reasoning_content` field on the delta. Return its text
    when present, otherwise None."""
    for attr in ("reasoning_content", "reasoning"):
        value = getattr(delta, attr, None)
        if value:
            return value if isinstance(value, str) else str(value)
    extra = getattr(delta, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            value = extra.get(key)
            if value:
                return value if isinstance(value, str) else str(value)
    return None


# The gpt-6 family is a reasoning family too: effort, no temperature, tools on Responses.
_FIXED_TEMPERATURE_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")


def _uses_flex(model: str | None) -> bool:
    """Whether this model's chat calls go to OpenAI's flex tier (about half
    the price, slower). Set by ``LLM_FLEX_MODELS``; empty turns it off."""
    wanted = {m.strip().lower() for m in (settings.llm_flex_models or "").split(",") if m.strip()}
    return bool(model) and model.lower() in wanted


def _fixed_temperature_model(model: str | None) -> bool:
    """OpenAI's reasoning models (gpt-5 and gpt-6 families, o-series) reject any
    ``temperature`` other than the default and answer 400 to the request.
    The agent's stored temperature is simply not sent to them; every other
    model (gpt-4.x, gpt-5-chat-latest, Ollama, vLLM, …) keeps receiving it."""
    name = (model or "").lower()
    if name.startswith("gpt-5-chat"):
        return False
    return name.startswith(_FIXED_TEMPERATURE_PREFIXES)


def _openai_effort(model: str | None, effort: str | None) -> str | None:
    """The agent's reasoning effort as OpenAI's reasoning models take it, or
    None to send nothing. Only those models (gpt-5 family, o-series) accept
    the parameter — any other model behind this endpoint answers 400 to it.
    OpenAI's scale tops out at ``high`` on most models, so the two deeper
    levels ask for ``high``; ``none`` asks for ``low``, the lightest level
    every one of them takes."""
    if not effort or not _fixed_temperature_model(model):
        return None
    if effort == NO_REASONING:
        return "low"
    return "high" if effort in ("xhigh", "max") else effort


_GPT_VERSION = re.compile(r"^gpt-(\d+)(?:\.(\d+))?")


def _takes_cache_breakpoints(model: str | None) -> bool:
    """Whether an OpenAI model takes explicit prompt-cache breakpoints: gpt-5.6
    and every later gpt. On these the implicit cache only matches the whole
    previous request, so a prefix shared by many requests is cached only
    where a breakpoint marks it."""
    found = _GPT_VERSION.match((model or "").lower())
    if not found:
        return False
    return (int(found.group(1)), int(found.group(2) or 0)) >= (5, 6)


def _system_as_developer_items(system: str, ttl: str) -> list[dict[str, Any]]:
    """The system prompt as the developer messages that open ``input``. The
    stable part — the agent's role and instructions, the same in every
    conversation — ends in a cache breakpoint, so every conversation reads it
    from the cache; the host's context (this user's state, which changes
    between turns) follows in a message of its own, after the mark, where a
    change in it never spoils the stable part's cache. Top-level
    ``instructions`` cannot carry a breakpoint."""
    stable, _, context = system.partition(SYSTEM_CONTEXT_SPLIT)
    items: list[dict[str, Any]] = []
    if stable.strip():
        items.append({
            "role": "developer",
            "content": [{
                "type": "input_text",
                "text": stable,
                "prompt_cache_breakpoint": {"mode": "explicit", "ttl": ttl},
            }],
        })
    if context.strip():
        items.append({"role": "developer", "content": [{"type": "input_text", "text": context}]})
    return items


def _router_effort(effort: str | None) -> str | None:
    """The agent's reasoning effort for OpenRouter's unified ``reasoning``
    field, which every reasoning model behind it takes; None to send nothing."""
    if not effort:
        return None
    if effort == NO_REASONING:
        return "low"
    return "high" if effort in ("xhigh", "max") else effort


def _needs_responses(
    model: str | None, tools: list[ToolDefinition] | None, builtin_tools: list[str] | None,
    reasoning_effort: str | None,
) -> bool:
    """Whether a turn must go through the Responses API: built-in tools run
    only there, and OpenAI's reasoning models refuse function tools together
    with a reasoning effort on chat completions."""
    return bool(builtin_tools) or bool(tools and _openai_effort(model, reasoning_effort))


class GenericProvider(StreamingTurnProvider):
    """OpenAI-compatible chat + embeddings provider.

    Constructed per LLMProvider row by the router (chat side) and once at
    process start by the host (embeddings side). Holds two AsyncOpenAI
    clients — one for chat (driven by the explicit api_key / base_url
    passed in) and one for embeddings (defaults to EMBEDDING_* env values).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        embedding_api_key: str | None = None,
        embedding_base_url: str | None = None,
        embedding_model: str | None = None,
        session_factory: Callable[
            [], AbstractAsyncContextManager[AsyncSession]
        ]
        | None = None,
    ):
        super().__init__(session_factory=session_factory)
        self._chat_client = AsyncOpenAI(
            api_key=api_key or "missing",
            base_url=base_url,
        )
        self._embed_client = AsyncOpenAI(
            api_key=(
                embedding_api_key
                or settings.embedding_api_key
                or "missing"
            ),
            base_url=embedding_base_url or settings.embedding_base_url,
        )
        self._default_model = default_model
        self._embedding_model = embedding_model or settings.embedding_model

    # ------------------------------------------------------------------ chat
    def _via_openrouter(self) -> bool:
        return "openrouter.ai" in str(getattr(self._chat_client, "base_url", ""))

    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        temperature: float,
        model: str | None,
        output_schema: dict[str, Any] | None,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        make_io: IOFactory | None = None,
        image_resolver: ImageResolver | None = None,
        builtin_tools: list[str] | None = None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
        context_policy: ContextPolicy | None = None,  # no such lever here
    ) -> list[dict[str, Any]]:
        split_system = system
        system = system.replace(SYSTEM_CONTEXT_SPLIT, "\n\n") if system else system
        # Chat-completions has nothing tied to local time; only the Responses
        # path (its web search) uses ``timezone``.
        # Agents with built-in tools (e.g. web_search) run on the Responses API,
        # which executes those tools server-side while still calling our function
        # tools. Same canonical blocks out, so AgentRunner is unchanged. Builtins
        # this API doesn't offer are dropped; none left → plain chat-completions.
        builtin_tools = _responses_builtins(builtin_tools) or None
        if _needs_responses(model or self._default_model, tools, builtin_tools, reasoning_effort):
            return await self._complete_via_responses(
                messages=messages,
                system=split_system,
                tools=tools,
                model=model,
                run_id=run_id,
                node_id=node_id,
                redis=redis,
                make_io=make_io,
                image_resolver=image_resolver,
                builtin_tools=builtin_tools,
                timezone=timezone,
                reasoning_effort=reasoning_effort,
            )
        accumulator = _StreamAccumulator()
        a_key = abort_key(run_id)

        # Where this assistant turn and its lifecycle events get persisted.
        # The caller injects a scope-bound factory (flow EventEmitter or chat
        # emitter); we call it with the short-lived sessions we open below, so
        # this loop never needs to know which context it's running in. Absent
        # an injection we default to the flow emitter for ``run_id`` — keeping
        # behavior identical for any direct caller.
        build_io = make_io or (
            lambda session: EventEmitter(session, redis, run_id)
        )

        # One assistant turn = one message_id. Generated here so that every
        # *_delta we publish AND the final AgentMessage row share the same
        # UUID — the frontend keys the rendered bubble off this id and can
        # match REST and WS frames byte-for-byte.
        message_id = uuid.uuid4()
        # Per-message stream cache key (NOT per-node). Parallel iterations
        # of the same ai_agent node each generate their own message_id
        # and therefore their own cache, so a sibling's _save_partial
        # never wipes our history out from under us mid-stream.
        s_key = stream_key(run_id, message_id)
        text_chunk_index = 0
        thinking_chunk_index = 0
        message_started = False
        # Sequence base for the live-only delta events. Captured from the
        # persisted agent_message_started so deltas sort right after it on
        # the client. Kept in a local because it's only meaningful within
        # this single stream — if the worker dies mid-stream the whole
        # turn is restarted with a fresh message_id, so there's nothing
        # to recover. The per-chunk increment lives in Redis (INCR on
        # delta_seq_key) so it survives any in-stream hiccups and stays
        # atomic across whatever process is driving the stream.
        delta_seq_base = 0
        delta_seq_redis_key = f"delta_seq:{run_id}:{message_id}"
        # Final-chunk token usage (when the provider honors stream_options).
        final_usage: Any = None
        served_tier: str | None = None

        # Pre-resolve attached-image media_ids to renderable URLs before the
        # (sync) message builder runs. Only when a resolver is injected — the
        # text-only path (no resolver) is byte-identical to before.
        image_urls = await self._resolve_image_urls(messages, image_resolver)

        resolved_model = model or self._default_model
        request: dict[str, Any] = {
            "model": resolved_model,
            "messages": _canonical_to_openai_messages(
                messages, system, image_urls or None
            ),
            "stream": True,
            # Ask the provider for a final usage-only chunk (real token counts).
            # It arrives with empty ``choices`` and is captured below; the
            # streamed/persisted output is unchanged (that chunk carries no
            # content), so the flow path stays behavior-identical.
            "stream_options": {"include_usage": True},
        }
        if tools:
            request["tools"] = _tools_to_openai(tools)
            request["tool_choice"] = "auto"
        if output_schema:
            # Use JSON schema response_format where supported; fall back to
            # `json_object` mode (the LLM is still constrained by the prompt).
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": output_schema,
                    "strict": True,
                },
            }

        if not _fixed_temperature_model(resolved_model):
            request["temperature"] = temperature
        effort = _openai_effort(resolved_model, reasoning_effort)
        if effort:
            request["reasoning_effort"] = effort
        elif self._via_openrouter() and _router_effort(reasoning_effort):
            request["extra_body"] = {"reasoning": {"effort": _router_effort(reasoning_effort)}}

        flex = _uses_flex(resolved_model)
        if flex:
            request["service_tier"] = "flex"

        try:
            stream = await self._open_chat_stream(request, flex=flex)
        except RateLimitError as exc:
            raise LLMRateLimitError(str(exc)) from exc

        try:
            events = ticking(_watched(stream))
            async for chunk in events:
                # The stop comes first: before any work, and in a silence too.
                if await redis.exists(a_key):
                    await events.aclose()
                    await self._save_partial(
                        accumulator, run_id, node_id, redis, message_id, build_io
                    )
                    raise AbortSignalError(run_id, node_id)
                if chunk is None:
                    continue
                # Usage rides the final chunk (empty choices); capture before
                # the choices guard skips it.
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    final_usage = chunk_usage
                served_tier = getattr(chunk, "service_tier", None) or served_tier
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta is None:
                    continue

                content_text = getattr(delta, "content", None)
                thinking_text = _extract_thinking_from_choice_delta(delta)
                tool_call_deltas = getattr(delta, "tool_calls", None)

                if content_text or thinking_text or tool_call_deltas:
                    if not message_started:
                        started_seq = await self._emit(
                            build_io,
                            run_id,
                            RunEventType.agent_message_started,
                            node_id,
                            {
                                "message_id": str(message_id),
                                "role": AgentMessageRole.assistant.value,
                            },
                        )
                        message_started = True
                        delta_seq_base = started_seq or 0
                        # Sidecar metadata for the WebSocket snapshot path:
                        # lets a reconnecting client reconstruct synthetic
                        # delta frames from the chunks RPUSH'd to s_key
                        # without having to query the DB for the started
                        # event's sequence.
                        await self._write_inflight_meta(
                            redis, run_id, node_id, message_id, delta_seq_base
                        )

                if content_text:
                    accumulator.add_text(content_text)
                    await self._push_stream(redis, s_key, "text", content_text)
                    chunk_seq = await self._next_delta_sequence(
                        redis, delta_seq_redis_key, delta_seq_base
                    )
                    await publish_run_event(
                        redis,
                        run_id,
                        RunEventType.agent_text_delta,
                        node_id,
                        {
                            "message_id": str(message_id),
                            "chunk_index": text_chunk_index,
                            "text": content_text,
                        },
                        chunk_seq,
                        event_id=delta_event_id(
                            message_id, "text", text_chunk_index
                        ),
                    )
                    text_chunk_index += 1

                if thinking_text:
                    accumulator.add_thinking(thinking_text)
                    await self._push_stream(
                        redis, s_key, "thinking", thinking_text
                    )
                    chunk_seq = await self._next_delta_sequence(
                        redis, delta_seq_redis_key, delta_seq_base
                    )
                    await publish_run_event(
                        redis,
                        run_id,
                        RunEventType.agent_thinking_delta,
                        node_id,
                        {
                            "message_id": str(message_id),
                            "chunk_index": thinking_chunk_index,
                            "text": thinking_text,
                        },
                        chunk_seq,
                        event_id=delta_event_id(
                            message_id, "thinking", thinking_chunk_index
                        ),
                    )
                    thinking_chunk_index += 1

                if tool_call_deltas:
                    accumulator.add_tool_call_delta(tool_call_deltas)
        except AbortSignalError:
            raise
        except RateLimitError as exc:
            await self._save_partial(
                accumulator, run_id, node_id, redis, message_id, build_io
            )
            raise LLMRateLimitError(str(exc)) from exc
        except Exception:
            await self._save_partial(
                accumulator, run_id, node_id, redis, message_id, build_io
            )
            raise

        if flex:
            logger.info("chat call model=%s service_tier requested=flex served=%s", resolved_model, served_tier)
        blocks, thinking = accumulator.to_canonical()
        async with self._session_factory() as db:
            emitter = build_io(db)
            await emitter.save_message(
                node_id=node_id,
                role=AgentMessageRole.assistant,
                content=blocks,
                is_partial=False,
                thinking=thinking,
                message_id=message_id,
            )
            if message_started:
                await emitter.emit(
                    RunEventType.agent_message_completed,
                    node_id=node_id,
                    payload={
                        "message_id": str(message_id),
                        "text_chunks": text_chunk_index,
                        "thinking_chunks": thinking_chunk_index,
                    },
                )
            # Record the turn's real token cost on the same session/transaction
            # as its transcript. Only when the provider returned usage — keeps
            # the no-usage path (and its tests) untouched.
            if final_usage is not None:
                await record_usage(
                    db,
                    scope_id=usage_scope(emitter, run_id),
                    message_id=message_id,
                    model=request["model"],
                    usage=final_usage,
                )
            await db.commit()
        await redis.delete(
            s_key, delta_seq_redis_key, inflight_meta_key(run_id, message_id)
        )
        return blocks

    # -------------------------------------------------------------- responses
    async def _open_chat_stream(self, request: dict[str, Any], *, flex: bool) -> Any:
        """Open the chat stream. On the flex tier a busy or slow provider is not
        a failure: the same request goes out once more on the standard tier."""
        if not flex:
            return await self._chat_client.chat.completions.create(**request)
        try:
            return await self._chat_client.with_options(
                timeout=settings.llm_flex_timeout_seconds
            ).chat.completions.create(**request)
        except (RateLimitError, APITimeoutError) as exc:
            logger.warning(
                "flex tier unavailable for %s (%s); retrying on the standard tier",
                request.get("model"), type(exc).__name__,
            )
            standard = {k: v for k, v in request.items() if k != "service_tier"}
            return await self._chat_client.chat.completions.create(**standard)

    async def _tool_writing(
        self, redis: Redis, run_id: uuid.UUID, node_id: str, message_id: uuid.UUID,
        seq_key: str, seq_base: int, payload: dict[str, Any],
    ) -> None:
        """A client tool call being written (see ``llm.tool_progress``)."""
        seq = await self._next_delta_sequence(redis, seq_key, seq_base)
        await publish_run_event(
            redis, run_id, RunEventType.tool_writing, node_id,
            {"message_id": str(message_id), **payload}, seq,
        )

    async def _complete_via_responses(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        model: str | None,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        make_io: IOFactory | None,
        image_resolver: ImageResolver | None,
        builtin_tools: list[str] | None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
    ) -> list[dict[str, Any]]:
        """One streaming turn via the OpenAI Responses API. Built-in tools (e.g.
        web_search) run server-side; our function tools come back as ``tool_use``
        blocks the AgentRunner executes and re-sends. Streams text/thinking deltas
        on the same channel + event ids as the chat-completions path, then persists
        the final turn (built from the authoritative ``response.completed`` output,
        so url citations and function calls are exact) + usage."""
        a_key = abort_key(run_id)
        build_io = make_io or (
            lambda session: EventEmitter(session, redis, run_id)
        )
        message_id = uuid.uuid4()
        s_key = stream_key(run_id, message_id)
        delta_seq_redis_key = f"delta_seq:{run_id}:{message_id}"
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        text_chunk_index = 0
        cites = _CiteFilter()
        thinking_chunk_index = 0
        final_response: Any = None
        writing = ToolWriting()
        call_index: dict[str, int] = {}

        image_urls = await self._resolve_image_urls(messages, image_resolver)
        request_model = model or self._default_model
        developer: list[dict[str, Any]] = []
        if (
            system
            and settings.responses_cache_breakpoints
            and not self._via_openrouter()
            and _takes_cache_breakpoints(request_model)
        ):
            developer = _system_as_developer_items(system, settings.responses_stable_cache_ttl)
        request: dict[str, Any] = {
            "model": request_model,
            "input": developer + _canonical_to_responses_input(messages, image_urls or None),
            "tools": _tools_to_responses(tools, builtin_tools, timezone=timezone),
            "stream": True,
        }
        if system and not developer:
            request["instructions"] = system.replace(SYSTEM_CONTEXT_SPLIT, "\n\n")
        if request["tools"]:
            request["tool_choice"] = "auto"
        effort = _openai_effort(request["model"], reasoning_effort)
        if effort:
            # The summary streams while the model thinks: what the screen
            # shows meanwhile, and the events that tell a long think from a
            # stalled stream.
            request["reasoning"] = {"effort": effort, "summary": settings.responses_reasoning_summary}
        elif self._via_openrouter() and _router_effort(reasoning_effort):
            request["reasoning"] = {"effort": _router_effort(reasoning_effort)}

        try:
            stream = await self._chat_client.responses.create(**request)
        except RateLimitError as exc:
            raise LLMRateLimitError(str(exc)) from exc

        # Emit the lifecycle start up front so deltas sort right after it; the
        # turn always yields text or a tool call.
        started_seq = await self._emit(
            build_io,
            run_id,
            RunEventType.agent_message_started,
            node_id,
            {"message_id": str(message_id), "role": AgentMessageRole.assistant.value},
        )
        delta_seq_base = started_seq or 0
        await self._write_inflight_meta(redis, run_id, node_id, message_id, delta_seq_base)

        try:
            events = ticking(_watched(stream))
            async for ev in events:
                if await redis.exists(a_key):
                    await events.aclose()
                    await self._save_partial_blocks(
                        text_parts, thinking_parts, run_id, node_id, redis,
                        message_id, build_io,
                    )
                    raise AbortSignalError(run_id, node_id)
                if ev is None:
                    continue
                etype = getattr(ev, "type", "")
                if etype == "response.completed":
                    final_response = ev.response
                elif etype in ("response.failed", "response.incomplete"):
                    # The server gave up on the turn: never an empty answer
                    # (a planner reads it as «no plan»), a failure the router
                    # tries again and then hands to the fallback.
                    r = getattr(ev, "response", None)
                    why = getattr(r, "error", None) or getattr(r, "incomplete_details", None)
                    raise LLMStreamStalled(f"stream ended {getattr(r, 'status', etype)}: {why}")
                elif etype == "response.output_text.delta":
                    delta = cites.feed(getattr(ev, "delta", "") or "")
                    if not delta:
                        continue
                    text_parts.append(delta)
                    await self._push_stream(redis, s_key, "text", delta)
                    seq = await self._next_delta_sequence(
                        redis, delta_seq_redis_key, delta_seq_base
                    )
                    await publish_run_event(
                        redis, run_id, RunEventType.agent_text_delta, node_id,
                        {
                            "message_id": str(message_id),
                            "chunk_index": text_chunk_index,
                            "text": delta,
                        },
                        seq,
                        event_id=delta_event_id(message_id, "text", text_chunk_index),
                    )
                    text_chunk_index += 1
                elif etype == "response.reasoning_summary_text.delta":
                    delta = getattr(ev, "delta", "") or ""
                    if not delta:
                        continue
                    thinking_parts.append(delta)
                    await self._push_stream(redis, s_key, "thinking", delta)
                    seq = await self._next_delta_sequence(
                        redis, delta_seq_redis_key, delta_seq_base
                    )
                    await publish_run_event(
                        redis, run_id, RunEventType.agent_thinking_delta, node_id,
                        {
                            "message_id": str(message_id),
                            "chunk_index": thinking_chunk_index,
                            "text": delta,
                        },
                        seq,
                        event_id=delta_event_id(
                            message_id, "thinking", thinking_chunk_index
                        ),
                    )
                    thinking_chunk_index += 1
                elif etype == "response.output_item.added" and getattr(ev.item, "type", "") == "function_call":
                    # A tool call being written: announced now, its input read
                    # as it streams (llm.tool_progress) — a whole plan takes a
                    # while, and the screen shows the phase it is on.
                    index = getattr(ev, "output_index", len(call_index))
                    call_index[getattr(ev.item, "id", "") or str(index)] = index
                    await self._tool_writing(
                        redis, run_id, node_id, message_id, delta_seq_redis_key, delta_seq_base,
                        writing.start(
                            index, getattr(ev.item, "call_id", None) or getattr(ev.item, "id", None) or "",
                            getattr(ev.item, "name", ""),
                        ),
                    )
                elif etype == "response.function_call_arguments.delta":
                    index = call_index.get(getattr(ev, "item_id", ""), getattr(ev, "output_index", -1))
                    payload = writing.feed(index, getattr(ev, "delta", "") or "")
                    if payload:
                        await self._tool_writing(
                            redis, run_id, node_id, message_id, delta_seq_redis_key, delta_seq_base, payload,
                        )
                elif etype.startswith("response.web_search_call."):
                    # Live "searching the web…" signal (in_progress/searching/
                    # completed). Pub/sub-only, sequenced like the deltas.
                    seq = await self._next_delta_sequence(
                        redis, delta_seq_redis_key, delta_seq_base
                    )
                    await publish_run_event(
                        redis, run_id, RunEventType.builtin_tool_call, node_id,
                        {
                            "message_id": str(message_id),
                            "tool": "web_search",
                            "status": etype.rsplit(".", 1)[-1],
                        },
                        seq,
                    )
                elif etype == "response.output_item.done":
                    item = getattr(ev, "item", None)
                    if getattr(item, "type", "") == "web_search_call":
                        action = getattr(item, "action", None)
                        seq = await self._next_delta_sequence(
                            redis, delta_seq_redis_key, delta_seq_base
                        )
                        await publish_run_event(
                            redis, run_id, RunEventType.builtin_tool_call, node_id,
                            {
                                "message_id": str(message_id),
                                "tool": "web_search",
                                "status": "result",
                                # The main query + every query the model actually ran.
                                "query": getattr(action, "query", None),
                                "queries": list(getattr(action, "queries", None) or []),
                            },
                            seq,
                        )
        except AbortSignalError:
            raise
        except RateLimitError as exc:
            await self._save_partial_blocks(
                text_parts, thinking_parts, run_id, node_id, redis, message_id, build_io
            )
            raise LLMRateLimitError(str(exc)) from exc
        except Exception:
            await self._save_partial_blocks(
                text_parts, thinking_parts, run_id, node_id, redis, message_id, build_io
            )
            raise

        if final_response is None:
            # Closed with no end: whatever streamed is not the turn.
            await self._save_partial_blocks(
                text_parts, thinking_parts, run_id, node_id, redis, message_id, build_io
            )
            raise LLMStreamStalled("stream closed without completing the response")
        # Final blocks from the authoritative completed response (exact citations
        # + function calls).
        blocks, thinking = _responses_output_to_blocks(final_response)

        async with self._session_factory() as db:
            emitter = build_io(db)
            await emitter.save_message(
                node_id=node_id,
                role=AgentMessageRole.assistant,
                content=blocks,
                is_partial=False,
                thinking=thinking,
                message_id=message_id,
            )
            await emitter.emit(
                RunEventType.agent_message_completed,
                node_id=node_id,
                payload={
                    "message_id": str(message_id),
                    "text_chunks": text_chunk_index,
                    "thinking_chunks": thinking_chunk_index,
                },
            )
            usage = getattr(final_response, "usage", None)
            if usage is not None:
                await record_usage(
                    db,
                    scope_id=usage_scope(emitter, run_id),
                    message_id=message_id,
                    model=request["model"],
                    usage=_ResponsesUsage(usage),
                )
            await db.commit()
        await redis.delete(
            s_key, delta_seq_redis_key, inflight_meta_key(run_id, message_id)
        )
        return blocks

    # ------------------------------------------------------------------ embed
    async def embed(self, text: str) -> list[float]:
        # OpenAI's text-embedding-3-* natively down-project via ``dimensions``
        # (so 1024-dim storage keeps their quality). Other OpenAI-compatible
        # backends (Ollama, TEI) reject unknown params — send it only where it
        # is understood; everyone else must already emit EMBEDDING_DIMENSIONS.
        kwargs: dict[str, Any] = {}
        if self._embedding_model.startswith("text-embedding-3"):
            kwargs["dimensions"] = settings.embedding_dimensions
        response = await self._embed_client.embeddings.create(
            model=self._embedding_model,
            input=text,
            **kwargs,
        )
        tokens = getattr(getattr(response, "usage", None), "prompt_tokens", None)
        if tokens:
            await record_embedding_usage(self._embedding_model, int(tokens))
        return list(response.data[0].embedding)

    # ----------------------------------------------------------------- helpers
    async def _save_partial(
        self,
        accumulator: _StreamAccumulator,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        message_id: uuid.UUID,
        build_io: IOFactory,
    ) -> None:
        # All three keys are per-message: deleting them on partial save
        # only affects this turn's cache, never a sibling iteration's
        # in-flight history.
        s_key = stream_key(run_id, message_id)
        d_key = f"delta_seq:{run_id}:{message_id}"
        m_key = inflight_meta_key(run_id, message_id)
        blocks, thinking = accumulator.to_canonical()
        if not blocks:
            await redis.delete(s_key, d_key, m_key)
            return
        try:
            async with self._session_factory() as db:
                emitter = build_io(db)
                await emitter.save_message(
                    node_id=node_id,
                    role=AgentMessageRole.assistant,
                    content=blocks,
                    is_partial=True,
                    thinking=thinking,
                    message_id=message_id,
                )
                await db.commit()
        except Exception:  # noqa: BLE001
            logger.exception(
                "failed to persist partial AgentMessage for run %s node %s",
                run_id,
                node_id,
            )
        await redis.delete(s_key, d_key, m_key)


__all__ = ["GenericProvider"]
