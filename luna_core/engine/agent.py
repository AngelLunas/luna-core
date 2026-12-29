"""Agent execution loop.

AgentRunner orchestrates one ai_agent node's worth of work:
  - rebuild canonical message history from AgentMessages
  - assemble the agent's tool list from three sources, in this order of
    priority for name collisions:
      1. context system tools (injected by the caller for this run only —
         e.g. ``yield_iteration`` for iterative nodes)
      2. catalog system tools (in-process handlers registered globally;
         eventually filtered per agent via ``AgentOperation``)
      3. MCP-advertised connector tools
  - call the LLM with the agent's system instructions
  - on tool_use blocks: dispatch each — system tools resolve to a local
    handler short-circuiting the MCP HTTP call; everything else hits the
    MCPClient. Persist results as user-role AgentMessages carrying
    tool_result blocks, loop.
  - on a terminal system tool firing successfully: exit the tool loop
    early and return the tool's input args as the agent's output.
  - on terminal text: optionally validate against agent.output_schema, return

Every message and tool interaction is persisted to AgentMessage. The provider
itself saves the assistant turn (partial-on-abort included); the runner only
saves the user-role envelopes around it (the incoming user message and any
tool_result responses).
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Callable, Collection
from types import SimpleNamespace
from dataclasses import dataclass, field
from typing import Any

import jsonschema
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from luna_core.core.config import settings
from luna_core.engine.client_view import for_client
from luna_core.engine.streaming import AgentIO
from luna_core.engine.tool_input import read_tool_input
from luna_core.llm.context import ContextPolicy
from luna_core.llm.base import AbortSignalError
from luna_core.llm.base import ToolDefinition as LLMToolDefinition
from luna_core.llm.router import LLMRouter
from luna_core.llm.stop import stop_asked, unless_stopped
from luna_core.mcp.client import MCPClient
from luna_core.mcp.schemas import ToolDefinition as MCPToolDefinition
from luna_core.mcp.system_tools import SystemTool, SystemToolRegistry, get_default_registry
from luna_core.mcp.system_tools.registry import TOOL_IMAGES
from luna_core.models.agent import Agent, AgentOperation, AgentSystemToolGrant
from luna_core.models.connector import Operation
from luna_core.models.event import AgentMessageRole, RunEventType
from luna_core.models.tool_approval import ToolApproval, ToolApprovalStatus
from luna_core.services.usage import usage_context
from luna_core.services.tool_approval import (
    create_pending_approvals,
    decisions_by_tool_use,
)

logger = logging.getLogger(__name__)


# These words are the turn's whole answer: once the cards are decided the agent
# adds a line at most, so a reply cut short here is never given at all.
_WORDS_BESIDE_APPROVAL = (
    "Your calls above await the user's approval and have not run. Write now, in the "
    "user's language, your reply to their last message — the whole of it, as full as "
    "it would be without the cards: what you see, what you make of it and what they "
    "should do. The cards come with the answer, they are not it: end with one sentence "
    "on what the cards will do once approved. Each card already says it waits for "
    "them, so do not say it, do not count the cards, and do not list options unless "
    "the choice between them is theirs. What you mean to do next is what follows once "
    "they are approved — never said as done. Text only — no tool calls."
)


_AWAITING_APPROVAL = "Not run yet: awaiting the user's approval."


_ALREADY_READ = (
    " Your message beside this call already reached the user: fix the call and send it again with no "
    "new words, unless what failed changes what you told them."
)


def _not_run(tool_use_id: str) -> dict[str, Any]:
    """The result of a call the user's stop left undone."""
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": "Not run: the user stopped the turn. Make it again if it is still needed.",
        "is_error": True,
    }


def _after_words(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A call that failed beside words the user already read: the fix goes
    out with no second copy of those words."""
    out = []
    for block in results:
        content = block.get("content")
        if block.get("is_error") and isinstance(content, str) and _ALREADY_READ not in content:
            block = {**block, "content": content + _ALREADY_READ}
        out.append(block)
    return out


_REPLY_READ = (
    "Your message beside the approval card was read by the user as your reply to them. From here say only "
    "what these results change for them, in a line — or nothing — never that reply again, whole or in part."
)


def _after_reply(results: list[dict[str, Any]], decisions: dict[str, Any]) -> list[dict[str, Any]]:
    """The decided calls of a turn whose words the user already read beside
    the cards: what failed as it ran is fixed with no new words, and the last
    result that ran says the reply is given. Resumed without it, a mentor
    whose approved call was followed by two more wrote its whole answer
    again. A card turned down is left as it is: what the user wrote in it is
    new and is answered — and then no result says the reply is given."""
    rejected = {
        tid for tid, d in decisions.items() if getattr(d, "status", None) == ToolApprovalStatus.rejected.value
    }
    ran = [b for b in results if b.get("tool_use_id") not in rejected]
    fixed = iter(_after_words(ran))
    out = [b if b.get("tool_use_id") in rejected else next(fixed) for b in results]
    if any(getattr(decisions[t], "reason", None) for t in rejected):
        return out
    for i in range(len(out) - 1, -1, -1):
        block = out[i]
        content = block.get("content")
        if (block.get("type") != "tool_result" or block.get("is_error") or block.get("tool_use_id") in rejected
                or not isinstance(content, str)):
            continue
        try:
            parsed = json.loads(content)
        except (TypeError, ValueError):
            parsed = None
        note = (json.dumps({**parsed, "reply_already_read": _REPLY_READ}, default=str)
                if isinstance(parsed, dict) else f"{content}\n{_REPLY_READ}")
        out[i] = {**block, "content": note}
        break
    return out


class _SilentIO:
    """An IO that streams nothing and keeps nothing: the resend of failed
    calls is read whole when it is back, and only its calls are kept."""

    def __init__(self, scope_id: uuid.UUID) -> None:
        self._scope_id = scope_id

    @property
    def scope_id(self) -> uuid.UUID:
        return self._scope_id

    @property
    def usage_scope_id(self) -> uuid.UUID:
        return self._scope_id

    def for_session(self, _db: Any) -> "_SilentIO":
        return self

    async def emit(self, event_type: Any, node_id: str | None = None, payload: dict[str, Any] | None = None) -> Any:
        return SimpleNamespace(sequence=0)

    async def save_message(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _settle(unsettled: dict[str, str], tool_uses: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    """Keep, by tool, the calls of this turn that failed and were not sent
    again since: an error is kept with its words, a later call of the same
    tool that ran clears it."""
    names = {tu.get("id"): tu.get("name", "") for tu in tool_uses}
    for block in results:
        name = names.get(block.get("tool_use_id")) if block.get("type") == "tool_result" else None
        if not name:
            continue
        if block.get("is_error"):
            content = block.get("content")
            unsettled[name] = content if isinstance(content, str) else json.dumps(content, default=str)
        else:
            unsettled.pop(name, None)


def _failed_beside(tool_uses: list[dict[str, Any]], unsettled: dict[str, str]) -> bool:
    """Whether a call of this message failed and comes back: the words written
    beside it are the reply it was meant to travel with."""
    return any(tu.get("name", "") in unsettled for tu in tool_uses)


def _retry_cue(unsettled: dict[str, str]) -> dict[str, Any]:
    """What the model reads when its turn would end with a call that failed
    and was never sent again: the error told it to fix and resend, and a
    model that went on to its question instead lost what the call carried
    (2026-12-12: `set_crop_intent` refused for its `medium`, the feed beside
    it never saved). A ``context`` block: the model reads it, the user never."""
    details = "; ".join(f"`{name}`: {error[:400]}" for name, error in unsettled.items())
    return {
        "type": "context",
        "context": (
            "(Before this turn ends: these calls failed earlier in it and were not sent again — "
            f"{details}. Send each again now, fixed as its error says, alone: no words to the user and "
            "no other call — what you already wrote and showed them stands. One that cannot be fixed is "
            "not sent.)"
        ),
    }


def _refusal_of(problems: list[str]) -> str:
    """What a gated call that cannot be proposed gets back. A field left out
    is said as missing — told its input «cannot be read… as real JSON», a
    model with valid JSON and no title answered the user instead of sending
    the call again, and the task was lost."""
    head = "Not run and not shown to the user: " + "; ".join(problems) + ". "
    if all(p.endswith("is required") for p in problems):
        return head + "Add what is missing and send this call again now, in this same turn, with no words to the user before it."
    if all("is not a field of this tool" in p for p in problems):
        return head + "Send this call again now without those fields — what they carried goes in the field the tool takes for it, or is left out — with no words to the user before it."
    if all("JSON" in p for p in problems):
        return head + "Send this call again now with each of those fields as real JSON, not text, with no words to the user before it."
    # A value the host refused (too long, out of range, a phase already past):
    # told «as real JSON», the planner resent the same text three times
    # (2026-12-11, risks over 40 characters).
    return head + "Fix each of those values as it says and send this call again now, with no words to the user before it."
_SHOWN_WITH_WORDS = (
    "Not shown yet: it goes on screen with the message you write now, which the user "
    "reads right above it."
)
_WORDS_BESIDE_CALL = "Write now, in the user's language, that message. Text only — no tool calls."


# Added to either cue when the model wrote something earlier in the turn: only
# it can tell a line on what it was about to look at from its reply.
_AFTER_EARLIER_WORDS = (
    " What you wrote earlier in this turn is already on their screen. A line on what you were "
    "about to look at or do is not your reply: write the reply now, whole. Only if the whole "
    "reply is already there, do not say it again: one sentence on what comes with it."
)


def _has_words(blocks: list[dict[str, Any]]) -> bool:
    return any(b.get("type") == "text" and (b.get("text") or "").strip() for b in blocks)


def _read_as_answer(message: dict[str, Any]) -> dict[str, Any]:
    """The paused message as the user read it: its words, shown beside the
    approval cards, were the turn's answer. A model that marks its messages'
    phase wrote them as ``commentary`` — they sat before calls — and, replayed
    so on the resume, a gpt-5.x model reads the answer as still owed and
    writes it again. Replayed as ``final_answer``, what follows the decided
    calls is only what they changed."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    return {
        **message,
        "content": [
            {**b, "phase": "final_answer"}
            if b.get("type") == "text" and b.get("phase") == "commentary"
            else b
            for b in content
        ],
    }


def _ends_quietly(
    blocks: list[dict[str, Any]],
    tool_uses: list[dict[str, Any]],
    system_by_name: dict[str, Any],
    results: list[dict[str, Any]],
) -> bool:
    """Whether the turn is over once these calls ran: the message already
    says something, every call in it is quiet (``SystemTool.quiet``) and none
    came back an error. Another pass here wrote the same message twice. Words
    the model marked ``commentary`` are its own «I go on»: the turn is not
    over — a gpt-5.x mentor said «Reescribo el plan», kept the books and was
    cut before it started the plan (2026-12-11). Its phase is replayed, so the
    next pass does not write them again."""
    if not tool_uses or not _has_words(blocks):
        return False
    if any(b.get("type") == "text" and b.get("phase") == "commentary" for b in blocks):
        return False
    if any(b.get("type") == "tool_result" and b.get("is_error") for b in results):
        return False
    return all(
        (tool := system_by_name.get(tu.get("name", ""))) is not None and getattr(tool, "quiet", False)
        for tu in tool_uses
    )


@dataclass
class SuspendedForApproval:
    """Returned by ``run``/``resume`` when a chat turn pauses awaiting human
    approval for one or more gated tool calls. The conversation is durable (the
    ``ToolApproval`` rows are persisted); resuming happens via ``resume`` once
    the rows are resolved."""

    approvals: list[ToolApproval] = field(default_factory=list)


def _should_reinvoke(
    tool_uses: list[dict[str, Any]],
    decisions: dict[str, ToolApproval],
) -> bool:
    """Decide whether to re-call the LLM after resolving a suspended turn.

    Re-invoke unless EVERY tool_use was rejected AND none carried a reason. Any
    executed tool (approved, or never gated → auto) or any reject-with-reason
    means the LLM should see the outcome and respond."""
    any_executed = False
    any_reason = False
    for tool_use in tool_uses:
        decision = decisions.get(tool_use.get("id", ""))
        if decision is None or decision.status != ToolApprovalStatus.rejected.value:
            any_executed = True  # approved or never-gated (auto)
        elif decision.reason:
            any_reason = True
    return any_executed or any_reason


class AgentRunnerError(RuntimeError):
    pass


class OutputSchemaValidationError(AgentRunnerError):
    pass


# Cap iterations defensively — a runaway agent that keeps emitting tool_use
# blocks should fail fast rather than loop forever.
MAX_TOOL_ITERATIONS = 16


def tool_iteration_limit(agent_name: str | None) -> int:
    """The agent's cap on tool-calling rounds: its entry in
    ``settings.agent_tool_iterations`` when it has one, else the default."""
    raw = settings.agent_tool_iterations
    if not raw or not agent_name:
        return MAX_TOOL_ITERATIONS
    try:
        limit = int(json.loads(raw).get(agent_name) or 0)
    except (ValueError, AttributeError, TypeError):
        logger.warning("agent_tool_iterations is not a JSON object of integers; using %d", MAX_TOOL_ITERATIONS)
        return MAX_TOOL_ITERATIONS
    return limit if limit > 0 else MAX_TOOL_ITERATIONS


# Operators flip this env var to dump every LLM round-trip (resolved
# system prompt, full message history, advertised tools, response
# blocks) at WARNING level so it surfaces in docker logs without
# touching log-level config. Off by default — the payloads are big.
_DEBUG_LLM_CALLS_ENV = "LUNA_DEBUG_LLM_CALLS"


def _debug_llm_calls_enabled() -> bool:
    return os.environ.get(_DEBUG_LLM_CALLS_ENV, "").lower() in (
        "1", "true", "yes", "on",
    )


def _truncate_for_log(value: Any, *, limit: int) -> str:
    """JSON-dump (or str-fallback) + truncate for one-line log readability."""
    if value is None:
        return "(none)"
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"… (+{len(text) - limit} bytes)"


class AgentRunner:
    def __init__(
        self,
        llm_router: LLMRouter,
        mcp_client: MCPClient,
        *,
        system_tool_registry: SystemToolRegistry | None = None,
    ):
        self._llm = llm_router
        self._mcp = mcp_client
        # Default to the process-wide registry. Tests pass an isolated
        # instance so they can register/unregister tools without leaking
        # into the global state.
        self._system_tools = system_tool_registry or get_default_registry()

    @property
    def system_tools(self) -> SystemToolRegistry:
        """The registry this runner dispatches system tools from."""
        return self._system_tools

    async def run(
        self,
        agent: Agent,
        history: list[dict[str, Any]],
        new_message: str | None,
        scope_id: uuid.UUID,
        node_id: str,
        emitter: AgentIO,
        db: AsyncSession,
        redis: Redis,
        system_prompt: str | None = None,
        context_tool_names: list[str] | None = None,
        extra_call_context: dict[str, Any] | None = None,
        approval_enabled: bool = False,
        attachments: list[dict[str, Any]] | None = None,
        image_resolver: Any | None = None,
        context_policy: ContextPolicy | None = None,
        spoke: bool = False,
        tool_names: Collection[str] | None = None,
        deferred_names: Collection[str] | None = None,
    ) -> dict[str, Any] | str | SuspendedForApproval:
        """``tool_names`` offers only those of the agent's tools in this run
        (None: every one it is granted), and ``deferred_names`` says which of
        them load on demand here instead of the grants' own choice — a host
        that runs one agent in passes with different jobs sends each pass
        only the tools its job uses."""
        # Every model call of this run is ledgered under the agent's name.
        with usage_context(agent_name=agent.name):
            return await self._run(
                agent, history, new_message, scope_id, node_id, emitter, db, redis,
                system_prompt=system_prompt,
                context_tool_names=context_tool_names,
                extra_call_context=extra_call_context,
                approval_enabled=approval_enabled,
                attachments=attachments,
                image_resolver=image_resolver,
                context_policy=context_policy,
                spoke=spoke,
                tool_names=tool_names,
                deferred_names=deferred_names,
            )

    async def _run(
        self,
        agent: Agent,
        history: list[dict[str, Any]],
        new_message: str | None,
        scope_id: uuid.UUID,
        node_id: str,
        emitter: AgentIO,
        db: AsyncSession,
        redis: Redis,
        system_prompt: str | None = None,
        context_tool_names: list[str] | None = None,
        extra_call_context: dict[str, Any] | None = None,
        approval_enabled: bool = False,
        attachments: list[dict[str, Any]] | None = None,
        image_resolver: Any | None = None,
        context_policy: ContextPolicy | None = None,
        spoke: bool = False,
        tool_names: Collection[str] | None = None,
        deferred_names: Collection[str] | None = None,
    ) -> dict[str, Any] | str | SuspendedForApproval:
        # ----- prepare tools ------------------------------------------------
        # A pass's own tool set, only when the host gives one.
        narrowed = {
            k: v for k, v in (("tool_names", tool_names), ("deferred_names", deferred_names)) if v is not None
        }
        llm_tools, system_by_name = await self._resolve_tools(
            db, agent.id, context_tool_names, **narrowed
        )
        # Per-agent set of tool names that require human approval before they
        # run. Only consulted when the caller opts in (chat); empty otherwise,
        # so the flow path is unchanged.
        approval_names = (
            await self._approval_required_names(db, agent.id)
            if approval_enabled
            else set()
        )

        # ----- build canonical message history -----------------------------
        # A user turn is text plus any attached media blocks (e.g.
        # {"type": "image", "media_id": ...}) — the caller passes attachments;
        # the provider renders them per the agent's vision capability.
        messages: list[dict[str, Any]] = list(history)
        user_content: list[dict[str, Any]] = []
        if new_message:
            user_content.append({"type": "text", "text": new_message})
        if attachments:
            user_content.extend(attachments)
        if user_content:
            await emitter.save_message(
                node_id=node_id,
                role=AgentMessageRole.user,
                content=user_content,
            )
            messages.append({"role": "user", "content": user_content})

        await emitter.emit(
            RunEventType.agent_thinking,
            node_id=node_id,
            payload={
                "agent_id": str(agent.id),
                "tools_available": len(llm_tools),
            },
        )

        # Call context threaded into every system tool handler. The
        # dispatcher merges per-call deltas (extra_call_context) so
        # callers like the iteration runtime can pass iteration_index
        # without us having to know about it here.
        call_context: dict[str, Any] = {
            "scope_id": scope_id,
            # Retained for the flow-iteration scratchpad tools (stash_records /
            # list_scratchpad), which partition by it. Equal to scope_id; chat
            # agents aren't granted those tools, so it's never read off a
            # conversation scope.
            "flow_run_id": scope_id,
            "node_id": node_id,
            "redis": redis,
            "db": db,
            # The engine handles a tool needs to compose a nested LLM call (e.g.
            # an ``inspect_image`` tool that runs a one-shot vision sub-agent via
            # ``run_sub_agent``). Exposed here so a host system tool reaches them
            # without the host having to re-wire its own router/client.
            "llm_router": self._llm,
            "mcp_client": self._mcp,
            "system_tool_registry": self._system_tools,
            # Which agent is running this tool. A host that attributes what its
            # tools write ("created by X") needs this: only the engine knows,
            # and asking the tool's own arguments would let the model claim
            # any author it likes.
            "agent_name": agent.name,
        }
        if extra_call_context:
            call_context.update(extra_call_context)

        # ----- tool-calling loop -------------------------------------------
        output_schema = agent.output_schema or None
        resolved_system = (
            system_prompt if system_prompt is not None else build_system_prompt(agent)
        )
        max_iterations = tool_iteration_limit(agent.name)
        # Whether the user already read words of this turn: a call that failed
        # beside them is sent again with no new words, and the message the
        # cards need is then the one already on screen — asking again for
        # «the whole of it» put the same answer before them twice. A turn
        # resumed after its cards were decided has spoken already (``spoke``).
        # ``said`` is any words of the turn; ``replied``, only those that stood
        # beside a call that failed or were read beside decided cards. A line
        # before a round of reads is words and not a reply: a card put up
        # after it still needs one.
        said = spoke
        replied = spoke
        # Calls of this turn that failed and were not sent again, by tool.
        unsettled: dict[str, str] = {}
        for iteration in range(max_iterations):
            if _debug_llm_calls_enabled():
                logger.warning(
                    "LLM call agent=%s model=%s node=%s iter=%d/%d\n"
                    "  system:   %s\n"
                    "  history:  %s\n"
                    "  tools:    %s\n"
                    "  tool_defs: %s",
                    agent.name,
                    agent.model,
                    node_id,
                    iteration + 1,
                    max_iterations,
                    _truncate_for_log(resolved_system, limit=4000),
                    _truncate_for_log(messages, limit=8000),
                    [t.name for t in llm_tools],
                    _truncate_for_log(
                        [
                            {
                                "name": t.name,
                                "description": t.description,
                                "input_schema": t.input_schema,
                            }
                            for t in llm_tools
                        ],
                        limit=4000,
                    ),
                )

            response_blocks = await self._llm.complete(
                provider_id=agent.llm_provider_id,
                messages=messages,
                system=resolved_system,
                tools=llm_tools,
                temperature=agent.temperature,
                model=agent.model,
                output_schema=output_schema if not llm_tools else None,
                run_id=scope_id,
                node_id=node_id,
                make_io=emitter.for_session,
                image_resolver=image_resolver,
                builtin_tools=list(getattr(agent, "builtin_tools", None) or []) or None,
                # The caller's timezone (a host passes it in extra_call_context):
                # whatever the provider ties to local time follows the user.
                timezone=call_context.get("timezone"),
                reasoning_effort=getattr(agent, "reasoning_effort", None),
                context_policy=context_policy,
            )

            if _debug_llm_calls_enabled():
                tool_uses_preview = [
                    {"name": b.get("name"), "input": b.get("input")}
                    for b in response_blocks
                    if b.get("type") == "tool_use"
                ]
                logger.warning(
                    "LLM response agent=%s node=%s iter=%d\n"
                    "  blocks_count: %d\n"
                    "  tool_uses:    %s\n"
                    "  full_blocks:  %s",
                    agent.name,
                    node_id,
                    iteration + 1,
                    len(response_blocks),
                    _truncate_for_log(tool_uses_preview, limit=2000)
                    if tool_uses_preview
                    else "(none — model produced text-only response)",
                    _truncate_for_log(response_blocks, limit=4000),
                )

            messages.append({"role": "assistant", "content": response_blocks})

            tool_uses = [b for b in response_blocks if b.get("type") == "tool_use"]
            spoke_before, replied_before = said, replied
            said = said or _has_words(response_blocks)
            if not tool_uses:
                if unsettled:
                    await self._resend_failed(
                        unsettled, [], messages=messages, agent=agent, system=resolved_system, tools=llm_tools,
                        approval_names=approval_names, system_by_name=system_by_name, call_context=call_context,
                        scope_id=scope_id, node_id=node_id, emitter=emitter, image_resolver=image_resolver,
                        context_policy=context_policy,
                    )
                return await self._finalize_output(response_blocks, output_schema)

            # Human-in-the-loop: if any tool_use in this turn needs approval for
            # this agent, suspend the WHOLE turn — persist the intent and return.
            # The assistant message (with its tool_use blocks) is already durable,
            # so resume reconstructs everything from the conversation. Nothing in
            # this turn executes until the user decides.
            if approval_names and any(
                tu.get("name", "") in approval_names for tu in tool_uses
            ):
                gated = [
                    tu for tu in tool_uses if tu.get("name", "") in approval_names
                ]
                # A proposal that cannot run is never put to the user: the
                # model gets the problem back and sends the call again.
                schemas = {t.name: t.input_schema for t in llm_tools}
                unreadable: dict[str, list[str]] = {}
                for tu in gated:
                    read, problems = read_tool_input(
                        tu.get("input") or {}, schemas.get(tu.get("name", ""), {}), check_unknown=True
                    )
                    tool = system_by_name.get(tu.get("name", ""))
                    if not problems and tool is not None and tool.expand_input is not None and len(gated) < len(tool_uses):
                        # It builds on what other calls write, and those of this
                        # turn only run once it is decided: it goes alone, after.
                        problems = ["send this call alone, in a message after the calls it builds on have run"]
                    if not problems:
                        # What the call names is filled in, and the whole is
                        # checked, before the user is asked to approve it.
                        read, problems = await _expanded(tool, read, call_context)
                    if problems:
                        unreadable[tu.get("id", "")] = problems
                    else:
                        tu["input"] = read
                if unreadable:
                    tool_result_blocks = await self._refuse_unreadable(
                        tool_uses,
                        unreadable=unreadable,
                        approval_names=approval_names,
                        system_by_name=system_by_name,
                        call_context=call_context,
                        emitter=emitter,
                        node_id=node_id,
                    )
                    _settle(unsettled, tool_uses, tool_result_blocks)
                    replied = replied or (_has_words(response_blocks) and _failed_beside(tool_uses, unsettled))
                    await emitter.save_message(
                        node_id=node_id,
                        role=AgentMessageRole.user,
                        content=tool_result_blocks,
                    )
                    messages.append({"role": "user", "content": tool_result_blocks})
                    continue
                # An approval request never reaches the user without words:
                # when the model went straight to its gated calls, it is asked
                # once for the message the user reads beside them.
                if not _has_words(response_blocks) and not replied_before:
                    await self._words_beside(
                        agent=agent,
                        messages=messages,
                        tool_uses=tool_uses,
                        result=_AWAITING_APPROVAL,
                        cue=_WORDS_BESIDE_APPROVAL + (_AFTER_EARLIER_WORDS if spoke_before else ""),
                        system=resolved_system,
                        tools=llm_tools,
                        scope_id=scope_id,
                        node_id=node_id,
                        emitter=emitter,
                        timezone=call_context.get("timezone"),
                        image_resolver=image_resolver,
                        context_policy=context_policy,
                    )
                # What needs no approval runs now: a write of what the user
                # told must not wait on a card they may never answer — held
                # with the gated ones, it was lost whenever the card was.
                ran_beside: list[dict[str, Any]] = []
                ungated = [tu for tu in tool_uses if tu.get("name", "") not in approval_names]
                if ungated and not any(
                    (tool := system_by_name.get(tu.get("name", ""))) is not None and tool.terminal
                    for tu in ungated
                ):
                    ran_beside, _t, _v = await self._execute_tool_uses(
                        ungated,
                        decisions=None,
                        system_by_name=system_by_name,
                        call_context=call_context,
                        emitter=emitter,
                        node_id=node_id,
                    )
                created = await create_pending_approvals(
                    db,
                    conversation_id=scope_id,
                    tool_uses=gated,
                    agent_name=agent.name,
                    ran_beside=ran_beside,
                )
                for ap in created:
                    await emitter.emit(
                        RunEventType.tool_approval_required,
                        node_id=node_id,
                        payload={
                            "approval_id": str(ap.id),
                            "tool_use_id": ap.tool_use_id,
                            "name": ap.tool_name,
                            "input": ap.tool_input,
                        },
                    )
                return SuspendedForApproval(approvals=created)

            # A call the user sees never reaches them alone: when the model
            # went straight to it, it is asked once for the words that go with
            # it, written above the call in the same message.
            cues = [
                tool.words_cue
                for tu in tool_uses
                if (tool := system_by_name.get(tu.get("name", ""))) is not None and tool.words_cue
            ]
            if cues and not _has_words(response_blocks) and not replied_before:
                words = await self._words_beside(
                    agent=agent,
                    messages=messages,
                    tool_uses=tool_uses,
                    result=_SHOWN_WITH_WORDS,
                    cue=" ".join(dict.fromkeys(cues)) + " " + _WORDS_BESIDE_CALL
                    + (_AFTER_EARLIER_WORDS if spoke_before else ""),
                    system=resolved_system,
                    tools=llm_tools,
                    scope_id=scope_id,
                    node_id=node_id,
                    emitter=emitter,
                    timezone=call_context.get("timezone"),
                    image_resolver=image_resolver,
                    context_policy=context_policy,
                )
                if words:
                    response_blocks.insert(0, words)

            tool_result_blocks, terminal_called, terminal_value = (
                await self._execute_tool_uses(
                    tool_uses,
                    decisions=None,
                    system_by_name=system_by_name,
                    call_context=call_context,
                    emitter=emitter,
                    node_id=node_id,
                )
            )
            if _has_words(response_blocks):
                tool_result_blocks = _after_words(tool_result_blocks)
            _settle(unsettled, tool_uses, tool_result_blocks)
            replied = replied or (_has_words(response_blocks) and _failed_beside(tool_uses, unsettled))

            # How the turn ends: a terminal system tool hands control back to
            # whoever injected it, with its arguments; a quiet message is the
            # reply. Either way a call of the turn that failed and was not sent
            # again is put back to the model first, silently (`_resend_failed`).
            exit_: tuple[str, Any] | None = None
            if terminal_called:
                exit_ = ("terminal", terminal_value)
            elif _ends_quietly(response_blocks, tool_uses, system_by_name, tool_result_blocks):
                exit_ = ("final", response_blocks)

            if exit_ is not None and unsettled:
                await self._resend_failed(
                    unsettled, tool_result_blocks, messages=messages, agent=agent, system=resolved_system,
                    tools=llm_tools, approval_names=approval_names, system_by_name=system_by_name,
                    call_context=call_context, scope_id=scope_id, node_id=node_id, emitter=emitter,
                    image_resolver=image_resolver, context_policy=context_policy,
                )
                return await self._end(exit_, output_schema)

            await emitter.save_message(
                node_id=node_id,
                role=AgentMessageRole.user,
                content=tool_result_blocks,
            )
            messages.append({"role": "user", "content": tool_result_blocks})

            if exit_ is not None:
                return await self._end(exit_, output_schema)

        raise AgentRunnerError(
            f"agent exceeded MAX_TOOL_ITERATIONS={max_iterations}"
        )

    async def _words_beside(
        self,
        *,
        agent: Agent,
        messages: list[dict[str, Any]],
        tool_uses: list[dict[str, Any]],
        result: str,
        cue: str,
        system: str,
        tools: list[LLMToolDefinition],
        scope_id: uuid.UUID,
        node_id: str,
        emitter: AgentIO,
        timezone: str | None,
        image_resolver: Any | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> dict[str, Any] | None:
        """One text-only completion for a turn whose calls reach the user with
        no words — paused for approval, or a call they see on screen: the calls
        are answered with ``result`` (not run yet), and the model writes, as
        ``cue`` says, what the user reads beside them. Returns the text block,
        also written into the turn's assistant message, ahead of its calls.
        Best-effort — the calls stand either way.

        A model that marks its messages' phase gets these words back as its
        ``commentary``: they sit before the calls, and replayed with no phase
        a gpt-5.x model reads them as an answer already given.

        It sends the turn's call exactly as the turn sent it (builtin tools,
        context policy, image resolver) plus the answer: the provider's prompt
        cache matches from byte 0, so the whole conversation is read from
        cache instead of paid again."""
        add = getattr(emitter, "add_text_to_last_assistant", None)
        live = getattr(emitter, "live_only", None)
        if add is None or live is None:
            return None  # no conversation to write into (a flow, an ephemeral scope)
        stream = live()
        ask = [
            *messages,
            {
                "role": "user",
                "content": [
                    *(
                        {
                            "type": "tool_result",
                            "tool_use_id": tu.get("id", ""),
                            "content": result,
                        }
                        for tu in tool_uses
                    ),
                    {"type": "text", "text": cue},
                ],
            },
        ]
        try:
            blocks = await self._llm.complete(
                provider_id=agent.llm_provider_id,
                messages=ask,
                system=system,
                tools=tools,
                temperature=agent.temperature,
                model=agent.model,
                output_schema=None,
                run_id=scope_id,
                node_id=node_id,
                make_io=stream.for_session,
                image_resolver=image_resolver,
                builtin_tools=list(getattr(agent, "builtin_tools", None) or []) or None,
                timezone=timezone,
                reasoning_effort=getattr(agent, "reasoning_effort", None),
                context_policy=context_policy,
            )
        except Exception:  # noqa: BLE001 — words are a courtesy, never a failure
            logger.warning("no words beside the calls for %s", agent.name, exc_info=True)
            return None
        texts = [b for b in blocks if b.get("type") == "text" and (b.get("text") or "").strip()]
        text = "\n\n".join(b["text"].strip() for b in texts)
        if not text:
            return None
        phase = "commentary" if any(b.get("phase") for b in texts) else None
        await add(text, phase=phase)
        return {"type": "text", "text": text, **({"phase": phase} if phase else {})}

    async def _refuse_unreadable(
        self,
        tool_uses: list[dict[str, Any]],
        *,
        unreadable: dict[str, list[str]],
        approval_names: set[str],
        system_by_name: dict[str, SystemTool],
        call_context: dict[str, Any],
        emitter: AgentIO,
        node_id: str,
    ) -> list[dict[str, Any]]:
        """The turn's results when a gated call cannot be read: that call gets
        its problems, the other gated calls wait for the corrected turn (they
        are proposed together), and the calls that need no approval run."""
        ran = {
            block["tool_use_id"]: block
            for block in (
                await self._execute_tool_uses(
                    [tu for tu in tool_uses if tu.get("name", "") not in approval_names],
                    decisions=None,
                    system_by_name=system_by_name,
                    call_context=call_context,
                    emitter=emitter,
                    node_id=node_id,
                )
            )[0]
        }
        blocks: list[dict[str, Any]] = []
        for tu in tool_uses:
            call_id = tu.get("id", "")
            if call_id in ran:
                blocks.append(ran[call_id])
                continue
            problems = unreadable.get(call_id)
            content = (
                _refusal_of(problems)
                if problems
                else "Not run: another call of this turn must be fixed first. Send it again with that one."
            )
            blocks.append(
                {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": True}
            )
            await emitter.emit(
                RunEventType.tool_result,
                node_id=node_id,
                payload={
                    "tool_use_id": call_id,
                    "name": tu.get("name", ""),
                    "is_error": True,
                    "output_preview": _preview(content),
                },
            )
        return blocks

    async def _execute_tool_uses(
        self,
        tool_uses: list[dict[str, Any]],
        *,
        decisions: dict[str, ToolApproval] | None,
        system_by_name: dict[str, SystemTool],
        call_context: dict[str, Any],
        emitter: AgentIO,
        node_id: str,
        already_ran: dict[str, dict[str, Any]] | None = None,
        stoppable: bool = True,
        as_read: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    ) -> tuple[list[dict[str, Any]], bool, Any]:
        """Run a turn's ``tool_use`` blocks into ``tool_result`` blocks.

        When ``decisions`` is supplied (resume after approval), a tool_use whose
        approval was **rejected** yields a rejection tool_result instead of
        running; approved or never-gated ones run normally. Returns
        ``(tool_result_blocks, terminal_called, terminal_value)``.

        A stop asked by the user ends the turn here (``AbortSignalError``):
        a call that only reads is dropped, one that writes finishes, and the
        rest never start. What ran is stored first, read through ``as_read``,
        so an answer asked for later goes on from it and writes nothing
        twice. Still run in spite of the stop: a call the user approved, and
        the quiet ones, which close a reply already on screen."""
        tool_result_blocks: list[dict[str, Any]] = []
        terminal_value: Any = None
        terminal_called = False
        redis = call_context.get("redis") if stoppable else None
        scope_id = call_context.get("scope_id")
        stopped = False
        for tool_use in tool_uses:
            tool_name = tool_use.get("name", "")
            tool_input = tool_use.get("input", {}) or {}
            tool_call_id = tool_use.get("id", "")

            if already_ran and tool_call_id in already_ran:
                tool_result_blocks.append(already_ran[tool_call_id])
                continue
            decision = decisions.get(tool_call_id) if decisions else None
            if (
                decision is not None
                and decision.status == ToolApprovalStatus.rejected.value
            ):
                content = "The user rejected this tool call and it was not run."
                if decision.reason:
                    # The only box the user can write in while a card waits is
                    # this one: what they write in it is as often a correction,
                    # a question or a new fact as a refusal.
                    content = (
                        "The user did not approve this call as proposed, and it was not run. "
                        f"They wrote: «{decision.reason}». That can be a correction, a question or "
                        "something new, not only a no — or a yes typed where the card asked for a "
                        "correction («sí», «así está bien»): answer what they wrote first. If it leaves "
                        "the call right, propose it again unchanged — after a yes, with one line that "
                        "the card is waiting for their tap; if it corrects it, propose the corrected "
                        "call; drop it only when they said they do not want it."
                    )
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": content,
                        "is_error": True,
                    }
                )
                await emitter.emit(
                    RunEventType.tool_result,
                    node_id=node_id,
                    payload={
                        "tool_use_id": tool_call_id,
                        "name": tool_name,
                        "is_error": True,
                        "output_preview": _preview(content),
                    },
                )
                continue

            system_tool = system_by_name.get(tool_name)
            if decision is None and not (system_tool is not None and system_tool.quiet):
                stopped = stopped or await stop_asked(redis, scope_id)
                if stopped:
                    tool_result_blocks.append(_not_run(tool_call_id))
                    continue

            # The approval holds the input as it was read before it was put to
            # the user (JSON text decoded, then expanded); the stored call is
            # read the same way, so only a real correction by the user counts
            # as an edit.
            if decision is not None and tool_name in system_by_name:
                tool_input, _ = read_tool_input(
                    tool_input, system_by_name[tool_name].input_schema
                )
            if tool_name in system_by_name and system_by_name[tool_name].expand_input is not None:
                expanded, problems = await _expanded(system_by_name[tool_name], tool_input, call_context)
                if problems and decision is not None and decision.status == ToolApprovalStatus.approved.value:
                    # It was read and checked before the user was asked: what a
                    # check says of it now never undoes their yes. It runs as
                    # they saw it, and the handler says what it cannot do.
                    expanded, problems = dict(decision.tool_input or tool_input), []
                if problems:
                    content = (
                        "Not run: its input cannot be used. " + "; ".join(problems)
                        + ". Send this call again with that fixed."
                    )
                    tool_result_blocks.append(
                        {"type": "tool_result", "tool_use_id": tool_call_id, "content": content, "is_error": True}
                    )
                    await emitter.emit(
                        RunEventType.tool_result,
                        node_id=node_id,
                        payload={
                            "tool_use_id": tool_call_id,
                            "name": tool_name,
                            "is_error": True,
                            "output_preview": _preview(content),
                        },
                    )
                    continue
                tool_input = expanded

            # Approved with corrected inputs (the user fixed the call in the
            # app's own form): it runs as approved, and says so in its result.
            edited = (
                decision is not None
                and decision.status == ToolApprovalStatus.approved.value
                and bool(decision.tool_input)
                and decision.tool_input != tool_input
            )
            if edited:
                tool_input = dict(decision.tool_input)
            # Approved as proposed: the result says the user approved it, so no
            # agent reading this turn later takes it for a write of its own.
            approved = (
                decision is not None
                and decision.status == ToolApprovalStatus.approved.value
                and not edited
            )

            await emitter.emit(
                RunEventType.tool_called,
                node_id=node_id,
                payload={
                    "tool_use_id": tool_call_id,
                    "name": tool_name,
                    "input": tool_input,
                },
            )

            if system_tool is not None:
                running = _invoke_system_tool(system_tool, tool_input, call_context)
                if system_tool.reads_only and decision is None and redis is not None:
                    try:
                        payload_content, is_error, images = await unless_stopped(redis, scope_id, node_id, running)
                    except AbortSignalError:
                        stopped = True
                        tool_result_blocks.append(_not_run(tool_call_id))
                        continue
                else:
                    payload_content, is_error, images = await running
                if edited:
                    payload_content = _note_edited(payload_content, tool_input)
                elif approved and not is_error:
                    payload_content = _note_approved(payload_content)
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": payload_content,
                        **({"images": images} if images else {}),
                        **({"is_error": True} if is_error else {}),
                    }
                )
                await emitter.emit(
                    RunEventType.tool_result,
                    node_id=node_id,
                    payload={
                        "tool_use_id": tool_call_id,
                        "name": tool_name,
                        "is_error": is_error,
                        # The model read it whole; the stream shows what a
                        # client may read of it.
                        "output_preview": _preview(_as_text(for_client(system_tool, payload_content))),
                    },
                )
                if system_tool.terminal and not is_error:
                    terminal_called = True
                    terminal_value = tool_input
                continue

            result = await self._mcp.call_tool(tool_name, tool_input)
            payload_content = (
                result.error_message if result.is_error else result.output
            )
            if not isinstance(payload_content, str):
                payload_content = json.dumps(payload_content, default=str)
            if edited:
                payload_content = _note_edited(payload_content, tool_input)
            elif approved and not result.is_error:
                payload_content = _note_approved(payload_content)

            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": payload_content,
                    **({"is_error": True} if result.is_error else {}),
                }
            )

            await emitter.emit(
                RunEventType.tool_result,
                node_id=node_id,
                payload={
                    "tool_use_id": tool_call_id,
                    "name": tool_name,
                    "is_error": result.is_error,
                    "output_preview": _preview(payload_content),
                },
            )

        if stopped:
            await emitter.save_message(
                node_id=node_id,
                role=AgentMessageRole.user,
                content=as_read(tool_result_blocks) if as_read else tool_result_blocks,
            )
            raise AbortSignalError(scope_id, node_id)
        return tool_result_blocks, terminal_called, terminal_value

    async def _end(self, exit_: tuple[str, Any], output_schema: Any) -> Any:
        """Close the turn the way it was ending: a terminal tool's arguments,
        or the final message read as the output."""
        kind, value = exit_
        if kind == "terminal":
            return value if isinstance(value, dict) else {}
        return await self._finalize_output(value, output_schema)

    async def _resend_failed(
        self,
        unsettled: dict[str, str],
        results: list[dict[str, Any]],
        *,
        messages: list[dict[str, Any]],
        agent: Agent,
        system: str | None,
        tools: list[LLMToolDefinition],
        approval_names: set[str],
        system_by_name: dict[str, Any],
        call_context: dict[str, Any],
        scope_id: uuid.UUID,
        node_id: str,
        emitter: AgentIO,
        image_resolver: Any,
        context_policy: Any,
    ) -> None:
        """The turn is ending with calls that failed and were never sent
        again: the model is put back to them once, with their errors, and
        whatever it sends again runs. Silent — nothing it writes reaches the
        user (its words, if any, are dropped: what they read stands), and
        when it sends nothing, nothing is kept but ``results``, the turn's
        last results still to be saved. A call that needs approval is not
        sent this way: it waits for the grower's next message."""
        cue = _retry_cue(unsettled)
        ask = [*messages, {"role": "user", "content": [*results, cue]}]
        try:
            blocks = await self._llm.complete(
                provider_id=agent.llm_provider_id,
                messages=ask,
                system=system,
                tools=tools,
                temperature=agent.temperature,
                model=agent.model,
                output_schema=None,
                run_id=scope_id,
                node_id=node_id,
                make_io=lambda _db: _SilentIO(scope_id),
                image_resolver=image_resolver,
                builtin_tools=list(getattr(agent, "builtin_tools", None) or []) or None,
                timezone=call_context.get("timezone"),
                reasoning_effort=getattr(agent, "reasoning_effort", None),
                context_policy=context_policy,
            )
        except Exception:  # noqa: BLE001 — a second chance, never a failure of the turn
            logger.warning("no resend of failed calls for %s", agent.name, exc_info=True)
            blocks = []
        resent = [b for b in blocks if b.get("type") == "tool_use"]
        if not resent or any(b.get("name", "") in (approval_names or set()) for b in resent):
            if results:
                await emitter.save_message(node_id=node_id, role=AgentMessageRole.user, content=results)
                messages.append({"role": "user", "content": results})
            return
        kept = [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking", "tool_use")]
        await emitter.save_message(node_id=node_id, role=AgentMessageRole.user, content=[*results, cue])
        messages.append({"role": "user", "content": [*results, cue]})
        await emitter.save_message(node_id=node_id, role=AgentMessageRole.assistant, content=kept)
        messages.append({"role": "assistant", "content": kept})
        ran, _terminal, _value = await self._execute_tool_uses(
            resent,
            decisions=None,
            system_by_name=system_by_name,
            call_context=call_context,
            emitter=emitter,
            node_id=node_id,
            # The reply is already on screen: a stop has nothing left to cut.
            stoppable=False,
        )
        await emitter.save_message(node_id=node_id, role=AgentMessageRole.user, content=ran)
        messages.append({"role": "user", "content": ran})

    async def resume(
        self,
        agent: Agent,
        history: list[dict[str, Any]],
        scope_id: uuid.UUID,
        node_id: str,
        emitter: AgentIO,
        db: AsyncSession,
        redis: Redis,
        system_prompt: str | None = None,
        context_tool_names: list[str] | None = None,
        extra_call_context: dict[str, Any] | None = None,
        image_resolver: Any | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> dict[str, Any] | str | SuspendedForApproval:
        """Resume a turn that suspended for approval.

        ``history`` ends with the assistant message holding the gated
        ``tool_use`` blocks, and every approval for this conversation is now
        resolved. Executes the decided tools (rejected → rejection tool_result),
        persists the tool_result message, then either re-invokes the LLM by
        continuing the loop (``run(new_message=None)``) or, when the whole turn
        was rejected with no reasons, ends the turn without calling the LLM."""
        if not history or history[-1].get("role") != "assistant":
            raise AgentRunnerError("resume: history must end with an assistant turn")
        tool_uses = [
            b for b in history[-1].get("content", []) if b.get("type") == "tool_use"
        ]
        if not tool_uses:
            raise AgentRunnerError("resume: last assistant message has no tool_use")

        decisions = await decisions_by_tool_use(db, scope_id)
        _, system_by_name = await self._resolve_tools(
            db, agent.id, context_tool_names
        )
        call_context: dict[str, Any] = {
            "scope_id": scope_id,
            "flow_run_id": scope_id,
            "node_id": node_id,
            "redis": redis,
            "db": db,
            "llm_router": self._llm,
            "mcp_client": self._mcp,
            "system_tool_registry": self._system_tools,
            "agent_name": agent.name,  # see run()
        }
        if extra_call_context:
            call_context.update(extra_call_context)

        for ap in decisions.values():
            await emitter.emit(
                RunEventType.tool_approval_resolved,
                node_id=node_id,
                payload={
                    "tool_use_id": ap.tool_use_id,
                    "name": ap.tool_name,
                    "status": ap.status,
                },
            )

        turn_ids = {tu.get("id", "") for tu in tool_uses}
        already_ran = {
            block.get("tool_use_id", ""): block
            for ap in decisions.values()
            if ap.tool_use_id in turn_ids
            for block in (ap.ran_beside or [])
        }
        # The words beside the cards were the reply: the decided calls come
        # back saying so, and the loop knows the turn has spoken.
        spoke = _has_words(history[-1].get("content") or [])
        tool_result_blocks, _terminal, _terminal_value = (
            await self._execute_tool_uses(
                tool_uses,
                decisions=decisions,
                system_by_name=system_by_name,
                call_context=call_context,
                emitter=emitter,
                node_id=node_id,
                already_ran=already_ran,
                as_read=(lambda results: _after_reply(results, decisions)) if spoke else None,
            )
        )
        if spoke:
            tool_result_blocks = _after_reply(tool_result_blocks, decisions)
        await emitter.save_message(
            node_id=node_id,
            role=AgentMessageRole.user,
            content=tool_result_blocks,
        )
        messages = [*history[:-1], _read_as_answer(history[-1]), {"role": "user", "content": tool_result_blocks}]

        if not _should_reinvoke(tool_uses, decisions):
            # Whole turn rejected with no reasons → don't call the LLM; the
            # rejection is recorded in history and the turn ends here.
            return ""

        # Continue the loop with the full reconstructed context and no new user
        # message — run() runs the loop over `messages` as-is.
        return await self.run(
            agent=agent,
            history=messages,
            new_message=None,
            scope_id=scope_id,
            node_id=node_id,
            emitter=emitter,
            db=db,
            redis=redis,
            system_prompt=system_prompt,
            context_tool_names=context_tool_names,
            extra_call_context=extra_call_context,
            approval_enabled=True,
            image_resolver=image_resolver,
            context_policy=context_policy,
            spoke=spoke,
        )

    async def compact(
        self,
        agent: Agent,
        history: list[dict[str, Any]],
        scope_id: uuid.UUID,
        db: AsyncSession,
        system_prompt: str | None = None,
        context_tool_names: list[str] | None = None,
        image_resolver: Any | None = None,
        timezone: str | None = None,
        instructions: str | None = None,
    ) -> dict[str, Any] | None:
        """Ask the agent's provider to summarize ``history`` — on the same
        model, system prompt and tools a turn would send, so the summary is
        written with everything the agent knows. The provider's native block,
        or ``None`` (no such lever, or it failed)."""
        llm_tools, _ = await self._resolve_tools(db, agent.id, context_tool_names)
        resolved_system = (
            system_prompt if system_prompt is not None else build_system_prompt(agent)
        )
        with usage_context(agent_name=agent.name):
            return await self._llm.compact(
                provider_id=agent.llm_provider_id,
                messages=history,
                system=resolved_system,
                tools=llm_tools,
                model=agent.model,
                run_id=scope_id,
                image_resolver=image_resolver,
                builtin_tools=list(getattr(agent, "builtin_tools", None) or []) or None,
                timezone=timezone,
                reasoning_effort=getattr(agent, "reasoning_effort", None),
                instructions=instructions,
            )

    async def count_prompt(
        self,
        agent: Agent,
        history: list[dict[str, Any]],
        db: AsyncSession,
        system_prompt: str | None = None,
        context_tool_names: list[str] | None = None,
        image_resolver: Any | None = None,
        timezone: str | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> int | None:
        """The input tokens the agent's next call over ``history`` would send
        — its own model, system prompt and tools, its tool results cleared
        as ``context_policy`` clears them — counted by its provider without
        running it; ``None`` when it can't be counted."""
        llm_tools, _ = await self._resolve_tools(db, agent.id, context_tool_names)
        resolved_system = (
            system_prompt if system_prompt is not None else build_system_prompt(agent)
        )
        return await self._llm.count_prompt(
            provider_id=agent.llm_provider_id,
            messages=history,
            system=resolved_system,
            tools=llm_tools,
            model=agent.model,
            image_resolver=image_resolver,
            builtin_tools=list(getattr(agent, "builtin_tools", None) or []) or None,
            timezone=timezone,
            reasoning_effort=getattr(agent, "reasoning_effort", None),
            context_policy=context_policy,
        )

    # ------------------------------------------------------------------ helpers
    async def _resolve_tools(
        self,
        db: AsyncSession,
        agent_id: uuid.UUID,
        context_tool_names: list[str] | None,
        *,
        tool_names: Collection[str] | None = None,
        deferred_names: Collection[str] | None = None,
    ) -> tuple[list[LLMToolDefinition], dict[str, SystemTool]]:
        """Assemble the agent's advertised tool list + the name→system-tool map
        the dispatcher uses. Context and catalog system tools are advertised
        first and win name collisions over MCP tools (the dispatcher checks the
        registry before the MCP client). ``tool_names`` narrows it to those of
        the agent's tools (a tool outside it is neither offered nor run);
        ``deferred_names`` replaces the grants' choice of what loads on demand."""
        allowed_names = await self._allowed_tool_names(db, agent_id)
        if tool_names is not None:
            only = set(tool_names)
            allowed_names = only if allowed_names is None else allowed_names & only

        catalog_tools = self._system_tools.list_catalog()
        if allowed_names is not None:
            catalog_tools = [t for t in catalog_tools if t.name in allowed_names]

        context_tools = self._system_tools.get_many(context_tool_names or [])

        mcp_tools = await self._mcp.list_tools()
        if allowed_names is not None:
            mcp_tools = [t for t in mcp_tools if t.name in allowed_names]

        deferred = (
            set(deferred_names) if deferred_names is not None
            else await self._deferred_tool_names(db, agent_id)
        )
        llm_tools = [
            *(_system_to_llm_tool(t) for t in context_tools),
            *(_system_to_llm_tool(t, deferred=t.name in deferred) for t in catalog_tools),
            *(_to_llm_tool(t) for t in mcp_tools),
        ]
        system_by_name: dict[str, SystemTool] = {
            t.name: t for t in (*context_tools, *catalog_tools)
        }
        return llm_tools, system_by_name

    async def _deferred_tool_names(self, db: AsyncSession, agent_id: uuid.UUID) -> set[str]:
        """System tools granted to load on demand (see AgentSystemToolGrant)."""
        result = await db.execute(
            select(AgentSystemToolGrant.tool_name).where(
                AgentSystemToolGrant.agent_id == agent_id,
                AgentSystemToolGrant.deferred.is_(True),
            )
        )
        return {row[0] for row in result.all()}

    async def _approval_required_names(
        self, db: AsyncSession, agent_id: uuid.UUID
    ) -> set[str]:
        """Tool names this agent must get human approval for — the union of MCP
        operations and system-tool grants flagged ``requires_approval``."""
        op_result = await db.execute(
            select(Operation.name)
            .join(AgentOperation, AgentOperation.operation_id == Operation.id)
            .where(
                AgentOperation.agent_id == agent_id,
                AgentOperation.requires_approval.is_(True),
            )
        )
        names = {row[0] for row in op_result.all()}

        grant_result = await db.execute(
            select(AgentSystemToolGrant.tool_name).where(
                AgentSystemToolGrant.agent_id == agent_id,
                AgentSystemToolGrant.requires_approval.is_(True),
            )
        )
        names |= {row[0] for row in grant_result.all()}
        return names

    async def _allowed_tool_names(
        self, db: AsyncSession, agent_id: uuid.UUID
    ) -> set[str] | None:
        """Return the set of tool names the agent may use, or ``None`` if
        the agent has no assignments of either kind (in which case all
        advertised tools are allowed — useful for trusted internal
        agents during development).

        Unions two sources:
          - ``AgentOperation`` rows → connector operation names (HTTP
            tools advertised by the MCP server)
          - ``AgentSystemToolGrant`` rows → in-process system tool names
            (catalog tools registered in
            ``luna_core.mcp.system_tools``)

        Both feed the same name-based filter the runner applies before
        building ``llm_tools``. Names are flat (no namespacing) because
        the catalog already disallows collisions across providers.
        """
        op_result = await db.execute(
            select(Operation.name)
            .join(
                AgentOperation,
                AgentOperation.operation_id == Operation.id,
            )
            .where(AgentOperation.agent_id == agent_id)
        )
        operation_names = {row[0] for row in op_result.all()}

        grant_result = await db.execute(
            select(AgentSystemToolGrant.tool_name).where(
                AgentSystemToolGrant.agent_id == agent_id
            )
        )
        system_tool_names = {row[0] for row in grant_result.all()}

        union = operation_names | system_tool_names
        return union or None

    async def _finalize_output(
        self,
        blocks: list[dict[str, Any]],
        output_schema: dict[str, Any] | None,
    ) -> dict[str, Any] | str:
        text = "".join(
            b.get("text", "") for b in blocks if b.get("type") == "text"
        ).strip()
        if not output_schema:
            return text

        parsed: Any
        try:
            parsed = json.loads(text) if text else {}
        except json.JSONDecodeError as exc:
            raise OutputSchemaValidationError(
                f"agent output was not valid JSON: {exc}"
            ) from exc
        try:
            jsonschema.validate(parsed, output_schema)
        except jsonschema.ValidationError as exc:
            raise OutputSchemaValidationError(
                f"agent output failed schema validation: {exc.message}"
            ) from exc
        return parsed


def build_system_prompt(
    agent: Agent,
    *,
    role: str | None = None,
    instructions: str | None = None,
) -> str:
    """Build the agent's system prompt.

    ``role`` and ``instructions`` overrides let the caller pass in
    template-resolved strings (e.g. with ``${context.profile.name}`` already
    substituted) without mutating the ORM record. ``None`` means "fall back
    to the agent record's verbatim field".
    """
    pieces = []
    actual_role = role if role is not None else agent.role
    actual_instructions = (
        instructions if instructions is not None else agent.instructions
    )
    if actual_role:
        pieces.append(f"Role: {actual_role}")
    if actual_instructions:
        pieces.append(actual_instructions)
    if agent.output_schema:
        pieces.append(
            "When you are finished using tools, return ONLY a JSON object "
            "matching this schema:\n" + json.dumps(agent.output_schema)
        )
    return "\n\n".join(pieces)


# Back-compat alias: previously private; kept so anything still importing the
# underscore name continues to work during the rollout.
_build_system_prompt = build_system_prompt


def _to_llm_tool(tool: MCPToolDefinition) -> LLMToolDefinition:
    return LLMToolDefinition(
        name=tool.name,
        description=tool.description,
        input_schema=tool.input_schema,
    )


def _system_to_llm_tool(tool: SystemTool, *, deferred: bool = False) -> LLMToolDefinition:
    return LLMToolDefinition(
        name=tool.name,
        description=tool.description,
        input_schema=tool.input_schema,
        deferred=deferred,
        strict=getattr(tool, "strict", False),
    )


async def _expanded(
    tool: SystemTool | None, tool_input: dict[str, Any], call_context: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """``(the input as the tool expands it, problems)`` — the input as it came
    when the tool has no expander; a ValueError it raises is the problem."""
    if tool is None or tool.expand_input is None:
        return tool_input, []
    try:
        return await tool.expand_input(dict(tool_input), call_context), []
    except ValueError as exc:
        return tool_input, [str(exc) or "its input cannot be used"]


async def _invoke_system_tool(
    tool: SystemTool,
    args: dict[str, Any],
    call_context: dict[str, Any],
) -> tuple[str, bool, list[dict[str, Any]]]:
    """Run a system tool handler, returning ``(payload_content, is_error, images)``.

    ``images`` are the pictures the handler put under ``TOOL_IMAGES``: they
    leave the text and ride the tool_result block, where a provider shows them.

    Agent-visible errors (handler returns an ``{"error": ...}`` dict OR
    raises an exception we treat as a domain error) become tool_result
    blocks with ``is_error=True`` so the agent can react. Programming
    errors raised by handlers (e.g. RuntimeError for missing call
    context) propagate up — those should never be silenced.
    """
    try:
        result = await tool.handler(args, call_context=call_context)
    except RuntimeError:
        # Programming errors propagate so the dispatcher's misuse
        # surfaces during development instead of being masked as a
        # tool_result the LLM treats as input.
        raise
    except Exception as exc:  # noqa: BLE001 — handler errors are domain errors
        return f"{type(exc).__name__}: {exc}", True, []

    images: list[dict[str, Any]] = []
    if isinstance(result, dict) and TOOL_IMAGES in result:
        images = [
            {"media_id": str(i["media_id"]), "note": str(i.get("note") or "")}
            for i in result[TOOL_IMAGES] or []
        ]
        result = {k: v for k, v in result.items() if k != TOOL_IMAGES}

    if isinstance(result, dict) and "error" in result and len(result) == 1:
        # Single-key {error: "..."} is the conventional "soft failure"
        # shape — surface as is_error=True so the agent retries.
        return str(result["error"]), True, []

    if isinstance(result, str):
        return result, False, []
    return json.dumps(result, default=str), False, images


_EDITED_NOTE = (
    "The user changed this call before approving it: it ran with `ran_with`, not with what you proposed. "
    "That is their decision — say what was recorded with their change and go on from it; never undo it, "
    "propose yours again or call it an error."
)


def _note_edited(content: str, tool_input: dict[str, Any]) -> str:
    """A result of a call the user corrected before approving: it says so, with
    what it ran, and that the change is theirs — a bare diff against its own
    proposal reads to a model like a fault to repair. A JSON object keeps being
    one (the note goes last, after what a client reads from its head); anything
    else gets the note on top."""
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        return json.dumps(
            {**parsed, "edited_by_user": {"ran_with": tool_input, "note": _EDITED_NOTE}}, default=str
        )
    return f"{_EDITED_NOTE}\nran_with: {json.dumps(tool_input, default=str)}\n{content}"


_APPROVED_NOTE = (
    "The user approved this call on screen before it ran: it was done with their consent. "
    "Never tell them it ran before they approved it."
)


def _note_approved(content: str) -> str:
    """A result of a call the user approved as proposed: it says so. A JSON
    object keeps being one (the note goes last); anything else gets the note
    on top."""
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        return json.dumps({**parsed, "approved_by_user": _APPROVED_NOTE}, default=str)
    return f"{_APPROVED_NOTE}\n{content}"


def _as_text(content: Any) -> str:
    """A result as text for its preview: a string as it is, anything else as JSON."""
    return content if isinstance(content, str) else json.dumps(content, default=str)


def _preview(text: str, limit: int = 240) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


__all__ = [
    "AgentRunner",
    "AgentRunnerError",
    "OutputSchemaValidationError",
    "build_system_prompt",
]
