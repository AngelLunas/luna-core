"""Anthropic Messages API provider.

Drives ``POST /v1/messages`` (streaming) through the official SDK. The
canonical block format the engine uses is already Anthropic-shaped, so the
translation is thin; what this module adds is everything a model-specific
request needs, and none of it is assumed from a model's name: the Models API
says, per model, which thinking types and effort levels it accepts, whether
it runs server-side web search, takes images, constrains output to a schema,
how many output tokens it may write and which fallback models it has. That
answer is cached per model (``anthropic_capabilities_ttl_seconds``).

Tool calling is the runner's, as with every provider: our tools go out as
client tools and come back as ``tool_use`` blocks the AgentRunner executes.
Built-in tools (``web_search``, ``web_fetch``) run server-side inside the
turn; a turn the server pauses mid-search is resumed in place.

Blocks the engine cannot rebuild from canonical fields alone — signed
reasoning, cited text, server-tool calls and results — carry their wire form
under ``native`` and are replayed verbatim, in order, when the turn comes
back as history: a model rejects a later call whose earlier reasoning was
altered.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import anthropic
from redis.asyncio import Redis

from luna_core.core.config import settings
from luna_core.engine.emitter import EventEmitter, publish_run_event
from luna_core.llm.base import (
    SYSTEM_CONTEXT_SPLIT,
    NO_REASONING,
    REASONING_EFFORTS,
    AbortSignalError,
    LLMRateLimitError,
    LLMRefusalError,
    ToolDefinition,
    abort_key,
    delta_event_id,
    inflight_meta_key,
    key_sorted,
    stream_key,
)
from luna_core.llm.providers._turn import (
    _LABELED_KINDS,
    HANDOFF_CUE,
    ImageResolver,
    SessionFactory,
    StreamingTurnProvider,
    _anthropic_usage_shim,
    _context_as_text,
    _data_url_to_image_block,
    _MediaLabels,
    _media_note,
    _tool_images,
    compaction_text,
)
from luna_core.llm.context import ContextPolicy, compaction_block
from luna_core.llm.stop import ticking
from luna_core.llm.tool_progress import ToolWriting
from luna_core.models.event import AgentMessageRole, RunEventType
from luna_core.services.usage import record_usage, usage_context, usage_scope

if TYPE_CHECKING:
    from luna_core.engine.streaming import IOFactory

logger = logging.getLogger(__name__)

# Server-side fallback on a policy decline: the API re-runs the request on
# the model it recommends for the decline's category, inside the same call.
# Reading a model's fallback list needs the first header; asking for the
# "default" routing needs the second.
_FALLBACK_LIST_BETA = "server-side-fallback-2026-06-01"
_FALLBACK_DEFAULT_BETA = "server-side-fallback-2026-07-01"

# Built-in tool versions, by whether the model can run code server-side: the
# newer versions filter results with code execution under the hood.
_WEB_TOOLS: dict[str, tuple[str, str]] = {
    # name → (version with dynamic filtering, basic version)
    "web_search": ("web_search_20260209", "web_search_20250305"),
    "web_fetch": ("web_fetch_20260209", "web_fetch_20250910"),
}

# Output cap when the Models API does not report one for a model.
_DEFAULT_MAX_TOKENS = 16000


def _supported(capability: Any) -> bool:
    return bool(getattr(capability, "supported", False))


#: What a call over an empty history sends as its one user message (never
#: stored): the system prompt says what to open with; this only says to.
OPENING_CUE = "(The conversation opens here. Speak first.)"

#: Added to the last user message when a turn ends with neither a word nor a
#: call: the grower would see nothing, and the model answers when asked again.
EMPTY_TURN_CUE = "(Your turn ended without a reply. Answer the last message.)"


def _says_anything(blocks: list[dict[str, Any]]) -> bool:
    """Whether a turn leaves the grower something: text, or a call of any kind."""
    return any(
        (b["type"] == "text" and b.get("text", "").strip()) or b["type"] not in ("text", "thinking")
        for b in blocks
    )


def _with_cue(messages: list[dict[str, Any]], cue: str) -> list[dict[str, Any]]:
    """``messages`` with ``cue`` closing the last user message (or as a new one)."""
    block = {"type": "text", "text": cue}
    if messages and messages[-1]["role"] == "user":
        last = messages[-1]
        content = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
        return [*messages[:-1], {**last, "content": [*content, block]}]
    return [*messages, {"role": "user", "content": [block]}]


class _ModelSpec:
    """What one model accepts, as the Models API reports it."""

    def __init__(self, info: Any) -> None:
        caps = getattr(info, "capabilities", None)
        self.model_id: str = info.id
        self.max_tokens: int = getattr(info, "max_tokens", None) or _DEFAULT_MAX_TOKENS
        thinking_types = getattr(getattr(caps, "thinking", None), "types", None)
        self.adaptive_thinking = _supported(getattr(thinking_types, "adaptive", None))
        effort = getattr(caps, "effort", None)
        self.efforts: tuple[str, ...] = (
            tuple(lvl for lvl in REASONING_EFFORTS if _supported(getattr(effort, lvl, None)))
            if _supported(effort)
            else ()
        )
        server_tools = getattr(caps, "server_tools", None)
        self.web_search = _supported(getattr(server_tools, "web_search", None))
        self.code_execution = _supported(getattr(server_tools, "code_execution", None))
        self.images = _supported(getattr(caps, "image_input", None))
        self.structured_outputs = _supported(getattr(caps, "structured_outputs", None))
        self.has_fallbacks = bool(getattr(info, "allowed_fallback_models", None))

    def effort_for(self, requested: str | None) -> str | None:
        """The requested level if the model takes it, else the deepest level
        it takes below that one; None when it takes none."""
        if not requested or not self.efforts or requested not in REASONING_EFFORTS:
            return None
        for level in reversed(REASONING_EFFORTS[: REASONING_EFFORTS.index(requested) + 1]):
            if level in self.efforts:
                return level
        return None


# The search that loads deferred tools on demand (server-side; same turn).
_TOOL_SEARCH = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}


def _is_connection_drop(exc: BaseException) -> bool:
    """A connection that broke or timed out (the SDK's own errors, or the HTTP
    transport's, which can surface mid-stream unwrapped) — not an API answer."""
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return True
    names = {"ReadError", "RemoteProtocolError", "ReadTimeout", "ConnectError", "ConnectTimeout",
             "WriteError", "PoolTimeout", "BrokenResourceError"}
    seen: BaseException | None = exc
    for _ in range(5):
        if seen is None:
            return False
        if type(seen).__name__ in names:
            return True
        seen = seen.__cause__ or seen.__context__
    return False


#: Schema keywords strict tool use does not take: the host validates them
#: itself once the input arrives, so they only leave the wire schema.
_STRICT_DROPPED = frozenset({
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "minItems", "maxItems", "uniqueItems", "minProperties", "maxProperties",
})


#: Tools whose strict schema the API refused, sent loose from then on (per
#: process: one refusal is enough to know).
_LOOSE_TOOLS: set[str] = set()


def _loosened(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same tools with no strict flag (their schema is still a valid one)."""
    return [{k: v for k, v in t.items() if k != "strict"} for t in tools]


def strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` as strict tool use takes it — every object closed
    (``additionalProperties: false``, a ``required`` list), the constraints it
    does not take left out — or None when it cannot be held to one: an object
    open to any key, or a schema that refers to itself."""
    if '"$ref"' in json.dumps(schema):
        return None

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: walk(v) for k, v in node.items() if k not in _STRICT_DROPPED}
        if out.get("type") == "object" or "properties" in out:
            if out.get("additionalProperties") not in (None, False) or not out.get("properties"):
                raise ValueError("an open object")
            out["additionalProperties"] = False
            out.setdefault("required", [])
        return out

    try:
        return walk(schema)
    except ValueError:
        return None


def _tools_to_anthropic(
    tools: list[ToolDefinition], *, strict_ok: bool = False, loose: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tool in tools:
        schema = dict(tool.input_schema or {})
        schema.setdefault("type", "object")
        if schema["type"] == "object":
            schema.setdefault("properties", {})
        item = {"name": tool.name, "description": tool.description, "input_schema": schema}
        if tool.strict and strict_ok and tool.name not in loose:
            held = strict_schema(schema)
            if held is not None:
                item["input_schema"] = held
                item["strict"] = True
        if tool.deferred:
            item["defer_loading"] = True
        out.append(item)
    # Deferred tools need the search that loads them, and at least one tool
    # in context: the search itself is never deferred.
    if any(t.deferred for t in tools):
        out.insert(0, dict(_TOOL_SEARCH))
    return out


_COMPACTION_BETA = "compact-2026-09-04"
_CONTEXT_EDITING_BETA = "context-management-2025-06-27"
# The summary caps the whole compaction call, its thinking included; a
# non-streamed call must also stay under the SDK's long-request guard.
_COMPACTION_MAX_TOKENS = 16_000


def _add_beta(request: dict[str, Any], beta: str) -> None:
    betas = request.setdefault("betas", [])
    if beta not in betas:
        betas.append(beta)


def _clear_tool_results(request: dict[str, Any], policy: ContextPolicy | None) -> None:
    """The oldest tool results are cleared server-side once the prompt passes
    the policy's threshold; the stored history stays whole."""
    if not (policy and policy.clear_tool_results_at and request.get("tools")):
        return
    _add_beta(request, _CONTEXT_EDITING_BETA)
    request["context_management"] = {"edits": [{
        "type": "clear_tool_uses_20250919",
        "trigger": {"type": "input_tokens", "value": policy.clear_tool_results_at},
        "keep": {"type": "tool_uses", "value": policy.keep_tool_results},
        "clear_at_least": {"type": "input_tokens", "value": policy.clear_at_least},
    }]}


def _is_compaction_message(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "compaction" for b in content
    )


def _log_cleared(final: Any, run_id: uuid.UUID) -> None:
    """What server-side context editing cleared on this call, if anything."""
    managed = getattr(final, "context_management", None)
    for edit in getattr(managed, "applied_edits", None) or []:
        logger.info(
            "context edited — scope=%s type=%s cleared_tool_uses=%s cleared_input_tokens=%s",
            run_id, getattr(edit, "type", "?"), getattr(edit, "cleared_tool_uses", "?"),
            getattr(edit, "cleared_input_tokens", "?"),
        )


def _deferred_index(tools: list[ToolDefinition]) -> str:
    """One line per deferred tool — its name and what it is for — so the
    model knows each exists and loads it by name instead of guessing a
    search. The definition itself arrives only when loaded."""
    lines = []
    for tool in tools:
        if not tool.deferred:
            continue
        first = (tool.description or "").strip().split("\n")[0]
        first = first.split(". ")[0].rstrip(".")
        if len(first) > 140:
            first = first[:137].rstrip() + "…"
        lines.append(f"- {tool.name}: {first}")
    if not lines:
        return ""
    return (
        "## Tools loaded on demand\n"
        "These tools exist but their definitions are not loaded. To use one, search "
        "for it by its exact name with `tool_search_tool_regex` (pattern: the name), "
        "then call it in the same turn.\n" + "\n".join(lines)
    )


def _server_tools(
    builtin_tools: list[str] | None, spec: _ModelSpec, timezone: str | None
) -> list[dict[str, Any]]:
    """The agent's built-in tools this model runs server-side. Names the
    provider has no equivalent for, or a model without server tools, are
    dropped (logged): an agent's builtin list is shared across providers."""
    out: list[dict[str, Any]] = []
    for name in builtin_tools or []:
        versions = _WEB_TOOLS.get(name)
        if versions is None or not spec.web_search:
            logger.warning(
                "anthropic provider: ignoring builtin tool %r for %s", name, spec.model_id
            )
            continue
        tool: dict[str, Any] = {
            "type": versions[0] if spec.code_execution else versions[1],
            "name": name,
        }
        # A search asked about "this week" answers for the user's week, not
        # the server's.
        if name == "web_search" and timezone:
            tool["user_location"] = {"type": "approximate", "timezone": timezone}
        if all(t["name"] != name for t in out):
            out.append(tool)
    return out


def _tool_result_content(payload: Any) -> str:
    return payload if isinstance(payload, str) else json.dumps(payload, default=str)


def _flatten_tool_block(block: dict[str, Any]) -> dict[str, Any] | None:
    """A history tool block as plain text, for a call that declares no tools
    (the API refuses tool blocks then)."""
    if block.get("type") == "tool_use":
        return {
            "type": "text",
            "text": f"[called {block.get('name')} with "
            f"{json.dumps(block.get('input', {}), default=str)}]",
        }
    if block.get("type") == "tool_result":
        return {
            "type": "text",
            "text": f"[tool result: {_tool_result_content(block.get('content'))}]",
        }
    return None


def _canonical_to_anthropic_messages(
    messages: list[dict[str, Any]],
    image_urls: dict[str, str] | None,
    *,
    tools_declared: bool,
    model: str | None = None,
    loadable: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Canonical history → Messages API ``messages``.

    ``loadable`` names the deferred tools this request's search can load
    (``None``: the request declares no search). A tool search replayed from an
    earlier turn — another agent's, after a handoff, or before the tools
    changed — keeps only the references this request can still resolve; with
    no search declared the search and its result are left out. The API
    rejects the whole request over a reference to a tool it does not have.

    A history that starts at a compaction sends the provider's signed block
    first, as an assistant message of its own — when the request runs on the
    model that wrote it; on another model (a handoff) the summary goes as
    text, which any model reads.

    Assistant blocks carrying ``native`` are replayed as written; reasoning
    from another provider (no ``native``) is dropped — it has no signature
    the API would accept. Attached media get the same ``img-N`` / ``vid-N``
    labels as every provider; a resolved one is shown after the text, in
    label order, so the note ``(shown below)`` matches the picture."""
    result: list[dict[str, Any]] = []
    labels = _MediaLabels(messages)
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", []) or []
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        compaction = compaction_block(msg)
        if compaction is not None:
            native = compaction.get("native")
            if native and model and compaction.get("model") == model:
                result.append({"role": "assistant", "content": [native]})
            else:
                result.append({"role": "user", "content": [{"type": "text", "text": compaction_text(compaction)}]})
            continue
        if role == "user":
            content = [_context_as_text(b) for b in content]
            parts: list[dict[str, Any]] = []
            for b in content:
                if b.get("type") != "tool_result":
                    continue
                if not tools_declared:
                    parts.append(_flatten_tool_block(b))
                    continue
                item: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": b.get("tool_use_id"),
                    "content": _tool_result_content(b.get("content")),
                }
                shown = _tool_images(b, image_urls)
                if shown:
                    body: list[dict[str, Any]] = [{"type": "text", "text": item["content"]}]
                    for note, url in shown:
                        image = _data_url_to_image_block(url) if url else None
                        body.append({"type": "text", "text": note})
                        if image is not None:
                            body.append(image)
                    item["content"] = body
                if b.get("is_error"):
                    item["is_error"] = True
                parts.append(item)
            texts = [b["text"] for b in content if b.get("type") == "text" and b.get("text")]
            notes: list[str] = []
            images: list[dict[str, Any]] = []
            for b in content:
                kind = b.get("type")
                if kind not in _LABELED_KINDS:
                    continue
                label = labels.next(kind)
                url = (image_urls or {}).get(str(b.get("media_id")))
                image = _data_url_to_image_block(url) if url else None
                notes.append(_media_note(kind, label, image is not None))
                if image is not None:
                    images.append(image)
            text = "\n".join([*texts, *notes])
            if text:
                parts.append({"type": "text", "text": text})
            parts.extend(images)
            if parts:
                result.append({"role": "user", "content": parts})
        elif role == "assistant":
            parts = []
            paired = _paired_server_calls(content)
            for b in content:
                btype = b.get("type")
                native = b.get("native")
                if native is not None and not _has_its_pair(native, paired):
                    # A server call stored without its result (or a result
                    # without its call): sent, the API refuses the whole
                    # request, and every turn after it fails (2026-12-11).
                    continue
                if not tools_declared and btype == "tool_use":
                    parts.append(_flatten_tool_block(b))
                elif not tools_declared and native is not None:
                    # Replayed server-tool or signed blocks need tools (or an
                    # untouched turn) to be valid; their text survives below.
                    if btype == "text" and b.get("text"):
                        parts.append({"type": "text", "text": b["text"]})
                elif native is not None:
                    replayed = _replayable_search(native, loadable)
                    if replayed is not None:
                        parts.append(replayed)
                elif btype == "text" and b.get("text"):
                    parts.append({"type": "text", "text": b["text"]})
                elif btype == "tool_use":
                    parts.append(
                        {
                            "type": "tool_use",
                            "id": b.get("id"),
                            "name": b.get("name"),
                            "input": key_sorted(b.get("input", {}) or {}),
                        }
                    )
            if parts:
                result.append({"role": "assistant", "content": parts})
        elif role == "system":
            text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
            if text:
                result.append({"role": "user", "content": [{"type": "text", "text": text}]})
    return result


def _paired_server_calls(content: list[dict[str, Any]]) -> set[str]:
    """The ids of the server-tool calls of one stored message that have their
    result beside them."""
    calls: set[str] = set()
    answered: set[str] = set()
    for b in content:
        native = b.get("native") if isinstance(b, dict) else None
        if not isinstance(native, dict):
            continue
        if native.get("type") == "server_tool_use" and native.get("id"):
            calls.add(native["id"])
        elif str(native.get("type", "")).endswith("_tool_result") and native.get("tool_use_id"):
            answered.add(native["tool_use_id"])
    return calls & answered


def _has_its_pair(native: dict[str, Any], paired: set[str]) -> bool:
    kind = str(native.get("type", ""))
    if kind == "server_tool_use":
        return native.get("id") in paired
    if kind.endswith("_tool_result") and "tool_use_id" in native:
        return native.get("tool_use_id") in paired
    return True


def _replayable_search(
    native: dict[str, Any], loadable: frozenset[str] | None
) -> dict[str, Any] | None:
    """A replayed block as this request can send it: a tool search (call or
    result) is dropped when no search is declared, and its result keeps only
    references to tools the search can load now. Any other block as is."""
    kind = native.get("type")
    is_call = kind == "server_tool_use" and native.get("name") == _TOOL_SEARCH["name"]
    if not is_call and kind != "tool_search_tool_result":
        return native
    if loadable is None:
        return None
    content = native.get("content")
    if is_call or not isinstance(content, dict) or "tool_references" not in content:
        return native
    refs = [r for r in content["tool_references"] if r.get("tool_name") in loadable]
    if len(refs) == len(content["tool_references"]):
        return native
    return {**native, "content": {**content, "tool_references": refs}}


def _dump(block: Any) -> dict[str, Any]:
    return block.model_dump(mode="json", exclude_none=True)


def _after_fallback(content: list[Any]) -> list[Any]:
    """A declined attempt's blocks the fallback model continued from: only its
    text stands before the last ``fallback`` marker (reasoning and calls made
    by the declined model are not part of the turn); the marker goes too."""
    last = max(
        (i for i, b in enumerate(content) if getattr(b, "type", None) == "fallback"),
        default=-1,
    )
    if last == -1:
        return list(content)
    kept = [b for b in content[:last] if getattr(b, "type", None) == "text"]
    return kept + list(content[last + 1 :])


def _to_canonical(content: list[Any]) -> list[dict[str, Any]]:
    """Final message content → canonical blocks, order kept exactly."""
    blocks: list[dict[str, Any]] = []
    for block in _after_fallback(content):
        btype = getattr(block, "type", None)
        if btype == "thinking":
            blocks.append(
                {"type": "thinking", "thinking": block.thinking or "", "native": _dump(block)}
            )
        elif btype == "redacted_thinking":
            blocks.append({"type": "thinking", "thinking": "", "native": _dump(block)})
        elif btype == "text":
            item: dict[str, Any] = {"type": "text", "text": block.text}
            if getattr(block, "citations", None):
                item["native"] = _dump(block)
            blocks.append(item)
        elif btype == "tool_use":
            blocks.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input or {},
                }
            )
        elif btype == "server_tool_use" and block.name == "web_search":
            query = (block.input or {}).get("query")
            blocks.append(
                {
                    "type": "web_search_call",
                    "id": block.id,
                    "queries": [query] if query else [],
                    "native": _dump(block),
                }
            )
        elif btype == "server_tool_use" and block.name == "web_fetch":
            blocks.append(
                {
                    "type": "web_fetch_call",
                    "id": block.id,
                    "url": (block.input or {}).get("url"),
                    "native": _dump(block),
                }
            )
        elif btype is not None:
            # Server-tool results and anything else the model returns: no
            # canonical meaning, kept only to be replayed in place.
            blocks.append({"type": "native", "native": _dump(block)})
    return blocks


def _search_hits(result_block: Any) -> list[dict[str, str]]:
    content = getattr(result_block, "content", None)
    if not isinstance(content, list):  # an error object, not a hit list
        return []
    return [
        {"title": getattr(hit, "title", "") or "", "url": hit.url}
        for hit in content
        if getattr(hit, "url", None)
    ]


class _Turn:
    """One assistant turn's streaming state, across paused rounds."""

    def __init__(self, run_id: uuid.UUID) -> None:
        self.message_id = uuid.uuid4()
        self.s_key = stream_key(run_id, self.message_id)
        self.d_key = f"delta_seq:{run_id}:{self.message_id}"
        self.started = False
        self.delta_seq_base = 0
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.text_chunk_index = 0
        self.thinking_chunk_index = 0
        self.blocks: list[dict[str, Any]] = []
        self.usage: dict[str, int] = {}
        self.model: str | None = None
        # server_tool_use id → (tool name, query or url), for the live events.
        self.server_calls: dict[str, tuple[str, str | None]] = {}
        # Client tool calls being written, for the live progress events.
        self.writing = ToolWriting()

    def add_usage(self, usage: Any) -> None:
        for key, value in (usage.model_dump() if usage is not None else {}).items():
            if isinstance(value, int):
                self.usage[key] = self.usage.get(key, 0) + value


class AnthropicProvider(StreamingTurnProvider):
    """Chat provider on the Anthropic Messages API."""

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str | None = None,
        session_factory: SessionFactory | None = None,
        client: Any | None = None,
    ) -> None:
        super().__init__(session_factory=session_factory)
        self._client = client or anthropic.AsyncAnthropic(
            api_key=api_key or "missing", base_url=base_url or None
        )
        self._specs: dict[str, tuple[float, _ModelSpec]] = {}
        self._latest: dict[str, tuple[float, str | None]] = {}

    # ------------------------------------------------------------ models API
    async def _spec(self, model: str) -> _ModelSpec:
        cached = self._specs.get(model)
        now = time.monotonic()
        if cached is not None and now - cached[0] < settings.anthropic_capabilities_ttl_seconds:
            return cached[1]
        info = await self._client.beta.models.retrieve(model, betas=[_FALLBACK_LIST_BETA])
        spec = _ModelSpec(info)
        self._specs[model] = (now, spec)
        return spec

    async def latest_model(self, line: str) -> str | None:
        """The newest active model of a model line ("haiku", "sonnet", "opus",
        …) as the Models API lists it; None when the line lists none."""
        now = time.monotonic()
        cached = self._latest.get(line)
        if cached is not None and now - cached[0] < settings.anthropic_capabilities_ttl_seconds:
            return cached[1]
        best: Any = None
        async for info in self._client.models.list():
            if getattr(info, "line", None) != line:
                continue
            if getattr(info, "lifecycle", "active") != "active":
                continue
            if best is None or info.created_at > best.created_at:
                best = info
        model = best.id if best is not None else None
        self._latest[line] = (now, model)
        return model

    async def fast_model(self) -> str | None:
        """The fast line's newest model — for side calls that need an answer,
        not depth."""
        return await self.latest_model("haiku")

    async def display_names(self, models: Iterable[str] = ()) -> dict[str, str]:
        """Model id → the name the provider shows for it ("Claude Opus …"):
        every model the Models API lists, plus each of ``models`` it does not
        list (an older or dated id the ledger still holds) looked up on its own.
        Unknown ids are left out."""
        names: dict[str, str] = {}
        async for info in self._client.models.list():
            names[info.id] = info.display_name
        for model in models:
            if model in names:
                continue
            try:
                info = await self._client.models.retrieve(model)
            except anthropic.NotFoundError:
                continue
            names[model] = info.display_name
        return names

    # ------------------------------------------------------------------ chat
    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        temperature: float,  # the current models take no sampling controls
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
        context_policy: ContextPolicy | None = None,
    ) -> list[dict[str, Any]]:
        if not model:
            raise ValueError("anthropic provider requires an explicit model")
        spec = await self._spec(model)
        build_io = make_io or (lambda session: EventEmitter(session, redis, run_id))
        request = await self._request(
            spec, messages=messages, system=system, tools=tools, model=model,
            image_resolver=image_resolver, builtin_tools=builtin_tools,
            timezone=timezone, reasoning_effort=reasoning_effort, output_schema=output_schema,
        )
        if spec.has_fallbacks:
            _add_beta(request, _FALLBACK_DEFAULT_BETA)
            request["fallbacks"] = "default"
        _clear_tool_results(request, context_policy)

        turn = _Turn(run_id)
        for _round in range(settings.anthropic_max_pause_continuations + 1):
            final = await self._stream_round_retrying(
                request, turn, run_id=run_id, node_id=node_id, redis=redis, build_io=build_io
            )
            turn.blocks.extend(_to_canonical(final.content))
            turn.add_usage(final.usage)
            turn.model = final.model
            _log_cleared(final, run_id)
            if final.stop_reason != "pause_turn":
                break
            # The server paused a long server-tool turn: hand its content back
            # and the model continues the same turn where it stopped.
            request["messages"] = [
                *request["messages"],
                {"role": "assistant", "content": [_dump(b) for b in final.content]},
            ]

        if final.stop_reason == "end_turn" and not _says_anything(turn.blocks):
            logger.warning("empty turn — scope=%s model=%s; asking once more", run_id, model)
            # The empty round's reasoning is dropped: the turn is the answer's.
            turn.blocks = []
            request["messages"] = _with_cue(request["messages"], EMPTY_TURN_CUE)
            final = await self._stream_round_retrying(
                request, turn, run_id=run_id, node_id=node_id, redis=redis, build_io=build_io
            )
            turn.blocks.extend(_to_canonical(final.content))
            turn.add_usage(final.usage)
            turn.model = final.model
            if final.stop_reason == "end_turn" and not _says_anything(turn.blocks):
                raise RuntimeError(f"{model} ended the turn twice without a reply")

        if final.stop_reason == "refusal":
            await self._save_partial_blocks(
                turn.text_parts, turn.thinking_parts, run_id, node_id, redis,
                turn.message_id, build_io,
            )
            details = getattr(final, "stop_details", None)
            category = getattr(details, "category", None)
            raise LLMRefusalError(
                f"{model} declined the request (category={category})", category
            )
        if final.stop_reason == "max_tokens" and any(
            b["type"] == "tool_use" for b in turn.blocks
        ):
            # A tool call cut off mid-input would run with half its arguments.
            await self._save_partial_blocks(
                turn.text_parts, turn.thinking_parts, run_id, node_id, redis,
                turn.message_id, build_io,
            )
            raise RuntimeError(
                f"{model} hit max_tokens ({spec.max_tokens}) inside a tool call"
            )

        thinking = (
            "\n\n".join(b["thinking"] for b in turn.blocks if b["type"] == "thinking" and b["thinking"])
            or None
        )
        async with self._session_factory() as db:
            emitter = build_io(db)
            await emitter.save_message(
                node_id=node_id,
                role=AgentMessageRole.assistant,
                content=turn.blocks,
                is_partial=False,
                thinking=thinking,
                message_id=turn.message_id,
            )
            if turn.started:
                await emitter.emit(
                    RunEventType.agent_message_completed,
                    node_id=node_id,
                    payload={
                        "message_id": str(turn.message_id),
                        "text_chunks": turn.text_chunk_index,
                        "thinking_chunks": turn.thinking_chunk_index,
                    },
                )
            if turn.usage:
                await record_usage(
                    db,
                    scope_id=usage_scope(emitter, run_id),
                    message_id=turn.message_id,
                    model=turn.model or model,
                    usage=_anthropic_usage_shim(turn.usage),
                )
            await db.commit()
        await redis.delete(
            turn.s_key, turn.d_key, inflight_meta_key(run_id, turn.message_id)
        )
        # Where the prompt's tokens came from — the only ground truth that the
        # prompt cache works: a healthy loop reads nearly everything and writes
        # only what the last turn added.
        logger.info(
            "anthropic call — scope=%s node=%s model=%s cache_read=%d cache_write=%d "
            "uncached=%d output=%d",
            run_id,
            node_id,
            turn.model or model,
            turn.usage.get("cache_read_input_tokens", 0),
            turn.usage.get("cache_creation_input_tokens", 0),
            turn.usage.get("input_tokens", 0),
            turn.usage.get("output_tokens", 0),
        )
        return turn.blocks

    async def compact(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        model: str | None,
        run_id: uuid.UUID,
        image_resolver: ImageResolver | None = None,
        builtin_tools: list[str] | None = None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
        instructions: str | None = None,
    ) -> dict[str, Any] | None:
        """Summarize ``messages`` into one signed compaction block (on-demand
        compaction), on the conversation's own model, ``system`` and tools.
        ``None`` when the model returned no summary — the caller carries on
        without one and may ask again later. Its usage is ledgered."""
        if not model:
            raise ValueError("anthropic provider requires an explicit model")
        spec = await self._spec(model)
        request = await self._request(
            spec, messages=messages, system=system, tools=tools, model=model,
            image_resolver=image_resolver, builtin_tools=builtin_tools,
            timezone=timezone, reasoning_effort=reasoning_effort, output_schema=None,
        )
        _add_beta(request, _COMPACTION_BETA)
        request["max_tokens"] = min(spec.max_tokens, _COMPACTION_MAX_TOKENS)
        request["compaction"] = {"type": "summarize", **({"instructions": instructions} if instructions else {})}
        response = await self._client.beta.messages.create(**request)
        await self._record_compaction_usage(response, run_id, model)
        if response.stop_reason != "compaction" or not response.content:
            logger.warning("compaction returned no summary — scope=%s stop=%s", run_id, response.stop_reason)
            return None
        return response.content[0].model_dump(exclude_none=True)

    async def count_prompt(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        model: str | None,
        image_resolver: ImageResolver | None = None,
        builtin_tools: list[str] | None = None,
        timezone: str | None = None,
        reasoning_effort: str | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> int:
        """The input tokens a call over ``messages`` would send — the very
        request a turn builds, its tool results cleared as the policy clears
        them, counted without running it (free, unbilled)."""
        if not model:
            raise ValueError("anthropic provider requires an explicit model")
        spec = await self._spec(model)
        request = await self._request(
            spec, messages=messages, system=system, tools=tools, model=model,
            image_resolver=image_resolver, builtin_tools=builtin_tools,
            timezone=timezone, reasoning_effort=reasoning_effort, output_schema=None,
        )
        request.pop("max_tokens", None)
        _clear_tool_results(request, context_policy)
        counted = await self._client.beta.messages.count_tokens(**request)
        return int(counted.input_tokens)

    async def _record_compaction_usage(self, response: Any, run_id: uuid.UUID, model: str) -> None:
        """A compaction reports its call under ``usage.iterations`` (the top
        level counts no reply); the ledger gets their sum."""
        totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        for item in getattr(response.usage, "iterations", None) or []:
            for key in totals:
                totals[key] += int(getattr(item, key, 0) or 0)
        if not any(totals.values()):
            return
        with usage_context(purpose="compaction"):
            async with self._session_factory() as db:
                await record_usage(db, scope_id=run_id, message_id=None, model=response.model or model,
                                   usage=_anthropic_usage_shim(totals))
                await db.commit()

    async def _request(
        self,
        spec: "_ModelSpec",
        *,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[ToolDefinition],
        model: str,
        image_resolver: ImageResolver | None,
        builtin_tools: list[str] | None,
        timezone: str | None,
        reasoning_effort: str | None,
        output_schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """The Messages API request a call (or a compaction of it) sends: the
        same model, system, tools, thinking and effort either way."""
        image_urls = (
            await self._resolve_image_urls(messages, image_resolver) if spec.images else {}
        )
        wire_tools = [
            *_server_tools(builtin_tools, spec, timezone),
            *_tools_to_anthropic(tools, strict_ok=spec.structured_outputs, loose=frozenset(_LOOSE_TOOLS)),
        ]
        wire_messages = _canonical_to_anthropic_messages(
            messages,
            image_urls or None,
            tools_declared=bool(wire_tools),
            model=model,
            loadable=(
                frozenset(t.name for t in tools if t.deferred)
                if any(t.deferred for t in tools)
                else None
            ),
        )
        if not wire_messages:
            # A turn over an empty history — the agent speaking first (a host's
            # opening question): the Messages API needs one message, so the
            # call carries a cue the conversation never stores.
            wire_messages = [{"role": "user", "content": [{"type": "text", "text": OPENING_CUE}]}]
        elif wire_messages[-1].get("role") == "assistant":
            # A hand-over right after the last agent spoke: the history ends
            # with its words, and the call needs the user's turn after them.
            wire_messages = [*wire_messages, {"role": "user", "content": [{"type": "text", "text": HANDOFF_CUE}]}]
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": spec.max_tokens,
            "messages": wire_messages,
            # Caches the longest stable prefix (tools, system, earlier turns):
            # every call of a tool loop re-reads it at a fraction of the cost.
            "cache_control": {"type": "ephemeral"},
        }
        # The agent's instructions and the tool index first, the host's context
        # for the conversation after, each with a breakpoint of its own: the
        # context changes when the grower's profile or method does, and only
        # what follows it is written again. The automatic breakpoint sits on the
        # last message, so a NEW conversation that shares tools + instructions
        # still finds an entry to read.
        stable, _, context = (system or "").partition(SYSTEM_CONTEXT_SPLIT)
        index = _deferred_index(tools)
        if index:
            stable = f"{stable}\n\n{index}" if stable else index
        blocks = [
            {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
            for text in (stable, context) if text
        ]
        if blocks:
            request["system"] = blocks
        if wire_tools:
            request["tools"] = wire_tools
        if spec.adaptive_thinking and reasoning_effort != NO_REASONING:
            # "summarized" streams a readable account of the reasoning; without
            # it the thinking arrives empty and the user sees only a pause.
            request["thinking"] = {"type": "adaptive", "display": "summarized"}
        output_config: dict[str, Any] = {}
        effort = spec.effort_for(reasoning_effort)
        if effort:
            output_config["effort"] = effort
        if output_schema and spec.structured_outputs:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        if output_config:
            request["output_config"] = output_config
        if any(_is_compaction_message(m) for m in wire_messages):
            # Every request that carries the signed summary names its beta.
            _add_beta(request, _COMPACTION_BETA)
        return request

    async def embed(self, text: str) -> list[float]:
        raise NotImplementedError(
            "the Anthropic API has no embeddings; the router uses its embedding provider"
        )

    # ------------------------------------------------------------- internals
    async def _stream_round_retrying(
        self,
        request: dict[str, Any],
        turn: _Turn,
        *,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        build_io: IOFactory,
    ) -> Any:
        """``_stream_round``, sent again when the connection drops — but only
        while no visible text of this round reached the user (retrying after
        that would show it twice). A dropped connection is a network fact,
        not an answer: the whole job should not fail on one."""
        attempt = 0
        while True:
            shown = len(turn.text_parts)
            thinking = len(turn.thinking_parts)
            try:
                return await self._stream_round(
                    request, turn, run_id=run_id, node_id=node_id, redis=redis, build_io=build_io,
                    retry_left=attempt < settings.anthropic_stream_retries,
                )
            except anthropic.BadRequestError as exc:
                # A strict schema the API will not take: the call goes again
                # loose, and that tool stays loose for this provider from now on.
                strict = [t for t in request.get("tools") or [] if t.get("strict")]
                if not strict or turn.text_parts:
                    raise
                _LOOSE_TOOLS.update(t["name"] for t in strict)
                logger.warning(
                    "strict tool schema refused (%s): %s sent loose from now on",
                    exc, ", ".join(t["name"] for t in strict),
                )
                request = {**request, "tools": _loosened(request["tools"])}
                del turn.thinking_parts[thinking:]
            except Exception as exc:  # noqa: BLE001 — sorted below
                if (
                    attempt >= settings.anthropic_stream_retries
                    or len(turn.text_parts) != shown
                    or not _is_connection_drop(exc)
                ):
                    raise
                attempt += 1
                del turn.thinking_parts[thinking:]
                logger.warning(
                    "anthropic round dropped (%s) — retry %d/%d for scope=%s node=%s",
                    type(exc).__name__, attempt, settings.anthropic_stream_retries, run_id, node_id,
                )
                await asyncio.sleep(2 * attempt)

    async def _stream_round(
        self,
        request: dict[str, Any],
        turn: _Turn,
        *,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        build_io: IOFactory,
        retry_left: bool = False,
    ) -> Any:
        a_key = abort_key(run_id)
        try:
            async with self._client.beta.messages.stream(**request) as stream:
                events = ticking(stream)
                async for event in events:
                    if await redis.exists(a_key):
                        await events.aclose()
                        await self._save_partial_blocks(
                            turn.text_parts, turn.thinking_parts, run_id, node_id,
                            redis, turn.message_id, build_io,
                        )
                        raise AbortSignalError(run_id, node_id)
                    if event is None:
                        continue
                    await self._on_event(event, turn, run_id, node_id, redis, build_io)
                return await stream.get_final_message()
        except AbortSignalError:
            raise
        except anthropic.RateLimitError as exc:
            await self._save_partial_blocks(
                turn.text_parts, turn.thinking_parts, run_id, node_id, redis,
                turn.message_id, build_io,
            )
            raise LLMRateLimitError(str(exc)) from exc
        except Exception as exc:
            # A drop that will be retried keeps no partial: the retry's answer
            # is the turn, and a saved fragment would sit beside it.
            if not (retry_left and not turn.text_parts and _is_connection_drop(exc)):
                await self._save_partial_blocks(
                    turn.text_parts, turn.thinking_parts, run_id, node_id, redis,
                    turn.message_id, build_io,
                )
            raise

    async def _on_event(
        self,
        event: Any,
        turn: _Turn,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        build_io: IOFactory,
    ) -> None:
        etype = getattr(event, "type", None)
        if etype == "content_block_start":
            await self._ensure_started(turn, run_id, node_id, redis, build_io)
            block = event.content_block
            btype = getattr(block, "type", None)
            if btype == "tool_use":
                await self._publish_writing(
                    turn, run_id, node_id, redis,
                    turn.writing.start(getattr(event, "index", 0), block.id, block.name),
                )
            elif btype == "server_tool_use" and block.name == "web_search":
                await self._publish_builtin(
                    turn, run_id, node_id, redis, {"tool": "web_search", "status": "searching"}
                )
            elif btype == "web_search_tool_result":
                _name, query = turn.server_calls.get(block.tool_use_id, ("web_search", None))
                await self._publish_builtin(
                    turn, run_id, node_id, redis, {"tool": "web_search", "status": "completed"}
                )
                await self._publish_builtin(
                    turn, run_id, node_id, redis,
                    {
                        "tool": "web_search",
                        "status": "result",
                        "query": query,
                        "queries": [query] if query else [],
                        "results": _search_hits(block),
                    },
                )
            elif btype == "web_fetch_tool_result":
                _name, url = turn.server_calls.get(block.tool_use_id, ("web_fetch", None))
                result = getattr(block, "content", None)
                fetched = {"tool": "web_fetch", "url": getattr(result, "url", None) or url}
                await self._publish_builtin(
                    turn, run_id, node_id, redis, {**fetched, "status": "completed"}
                )
                await self._publish_builtin(
                    turn, run_id, node_id, redis, {**fetched, "status": "result"}
                )
        elif etype == "content_block_stop":
            block = getattr(event, "content_block", None)
            if getattr(block, "type", None) != "server_tool_use":
                return
            args = block.input or {}
            if block.name == "web_search":
                turn.server_calls[block.id] = ("web_search", args.get("query"))
            elif block.name == "web_fetch":
                turn.server_calls[block.id] = ("web_fetch", args.get("url"))
                await self._publish_builtin(
                    turn, run_id, node_id, redis,
                    {"tool": "web_fetch", "status": "fetching", "url": args.get("url")},
                )
        elif etype == "content_block_delta":
            delta = event.delta
            dtype = getattr(delta, "type", None)
            if dtype == "text_delta" and delta.text:
                await self._publish_delta(turn, run_id, node_id, redis, "text", delta.text)
            elif dtype == "thinking_delta" and delta.thinking:
                await self._publish_delta(
                    turn, run_id, node_id, redis, "thinking", delta.thinking
                )
            elif dtype == "input_json_delta":
                payload = turn.writing.feed(
                    getattr(event, "index", 0), getattr(delta, "partial_json", "") or ""
                )
                if payload is not None:
                    await self._publish_writing(turn, run_id, node_id, redis, payload)

    async def _ensure_started(
        self,
        turn: _Turn,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        build_io: IOFactory,
    ) -> None:
        if turn.started:
            return
        started_seq = await self._emit(
            build_io,
            run_id,
            RunEventType.agent_message_started,
            node_id,
            {"message_id": str(turn.message_id), "role": AgentMessageRole.assistant.value},
        )
        turn.started = True
        turn.delta_seq_base = started_seq or 0
        await self._write_inflight_meta(
            redis, run_id, node_id, turn.message_id, turn.delta_seq_base
        )

    async def _publish_delta(
        self,
        turn: _Turn,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        kind: str,
        text: str,
    ) -> None:
        if kind == "text":
            turn.text_parts.append(text)
            index = turn.text_chunk_index
            turn.text_chunk_index += 1
            event_type = RunEventType.agent_text_delta
        else:
            turn.thinking_parts.append(text)
            index = turn.thinking_chunk_index
            turn.thinking_chunk_index += 1
            event_type = RunEventType.agent_thinking_delta
        await self._push_stream(redis, turn.s_key, kind, text)
        seq = await self._next_delta_sequence(redis, turn.d_key, turn.delta_seq_base)
        await publish_run_event(
            redis,
            run_id,
            event_type,
            node_id,
            {"message_id": str(turn.message_id), "chunk_index": index, "text": text},
            seq,
            event_id=delta_event_id(turn.message_id, kind, index),
        )

    async def _publish_builtin(
        self,
        turn: _Turn,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        payload: dict[str, Any],
    ) -> None:
        """Live built-in tool activity — the same ``builtin_tool_call`` event
        every provider publishes (web_search: searching → completed → result
        with the hits; web_fetch: fetching → completed → result)."""
        seq = await self._next_delta_sequence(redis, turn.d_key, turn.delta_seq_base)
        await publish_run_event(
            redis,
            run_id,
            RunEventType.builtin_tool_call,
            node_id,
            {"message_id": str(turn.message_id), **payload},
            seq,
        )

    async def _publish_writing(
        self,
        turn: _Turn,
        run_id: uuid.UUID,
        node_id: str,
        redis: Redis,
        payload: dict[str, Any],
    ) -> None:
        """A client tool call being written (see ``llm.tool_progress``)."""
        seq = await self._next_delta_sequence(redis, turn.d_key, turn.delta_seq_base)
        await publish_run_event(
            redis,
            run_id,
            RunEventType.tool_writing,
            node_id,
            {"message_id": str(turn.message_id), **payload},
            seq,
        )


__all__ = ["AnthropicProvider"]
