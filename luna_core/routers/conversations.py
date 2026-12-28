"""Conversation router — generic AI-chat surface for host apps.

CRUD over the conversation primitive + a ``send_message`` turn driven by
``ChatRunner`` + a ``/stream`` WebSocket. The CRUD endpoints are self-contained;
the turn endpoints need chat infrastructure the **host wires into ``app.state``**,
so luna-core stays free of any host's agent/tool/metering choices:

    app.state.chat_runner: ChatRunner                      # required for turns
    app.state.chat_agent_resolver: AgentResolver           # required for turns
    app.state.chat_metering_hook:                          # optional
        Callable[[MeteringContext], Awaitable[None]] | None
    app.state.chat_suspended_hook:                         # optional
        Callable[[MeteringContext], Awaitable[None]] | None
    app.state.chat_context_policy:                         # optional
        Callable[[AsyncSession, Agent], Awaitable[ContextPolicy | None]]

The resolver picks which agent answers a given conversation (a host with one
orchestrator just returns it; see ``AgentResolver`` for the routing-aware
shape a multi-agent host can opt into); the metering hook, if set, runs after
each turn; the suspended hook, if set, after a turn that paused on an approval
card — what the turn said is already final, and a card the user never decides
would otherwise leave it out of whatever the host does after a turn.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, status, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from luna_core.core.db import AsyncSessionLocal
from luna_core.core.dependencies import (
    CurrentUser,
    DBSession,
    RedisClient,
    get_redis_client,
)
from luna_core.core.config import settings
from luna_core.core.security import decode_access_token
from luna_core.engine.agent import SuspendedForApproval
from luna_core.engine.chat import ChatRunner, ConversationIO
from luna_core.engine.client_view import history_for_client
from luna_core.mcp.system_tools import get_default_registry
from luna_core.llm.base import SYSTEM_CONTEXT_SPLIT, AbortSignalError, abort_key
from luna_core.llm.context import ContextPolicy
from luna_core.engine.websocket import WebSocketManager
from luna_core.models.agent import Agent
from luna_core.models.conversation import Conversation, ConversationMessage, ConversationMessageRole
from luna_core.models.tool_approval import ToolApprovalStatus
from luna_core.schemas.conversation import (
    ConversationCreate,
    ConversationMessageRead,
    ConversationRead,
    ConversationTurnRead,
    ConversationUpdate,
    SendMessageRequest,
    SendMessageResponse,
)
from luna_core.schemas.tool_approval import (
    ToolApprovalBulkApprove,
    ToolApprovalDecision,
    ToolApprovalRead,
)
from luna_core.models.event import RunEventType
from luna_core.services.agent_routing import ROUTING_NODE, handoff_note, handoff_preamble
from luna_core.services.auto_title import maybe_title_conversation
from luna_core.services.turn_lock import conversation_turn, turn_running
from luna_core.services.usage import usage_context
from luna_core.services.flow import build_run_stream_snapshot
from luna_core.services.conversation import (
    ConversationNotFound,
    close_stopped_turn,
    create_conversation,
    delete_conversation,
    get_conversation,
    last_user_message,
    list_conversations,
    list_messages,
    update_conversation_title,
)
from luna_core.services.tool_approval import (
    ToolApprovalNotFound,
    ToolApprovalNotPending,
    approve_many,
    count_pending,
    decide,
    get_approval,
    list_approvals,
    reject_pending_with_reason,
    should_cascade_rejection,
)

router = APIRouter(prefix="/conversations", tags=["conversations"])

logger = logging.getLogger(__name__)

# The resolver picks which agent answers a conversation's next turn. Two
# accepted shapes:
#   (db, conversation)                       — the original contract
#   (db, conversation, *, query, io)         — routing-aware: also receives the
#       turn's new user text (None on continuations/resumes) and a
#       ConversationIO to emit routing lifecycle events (routing_started /
#       routing_decided) on the conversation's live channel. A host that
#       classifies cold-start turns (see services.agent_routing) uses both.
# ``_resolve_agent`` inspects the callable once per call and passes only what
# it accepts, so existing hosts keep working unchanged.
AgentResolver = Callable[..., Awaitable[Agent]]

# Multi-agent handoff: after a turn, the resolver is consulted again; if a tool
# changed which agent is active (e.g. a terminal ``route_to_*`` tool), the same
# request continues with the new agent on the existing history. Capped so a
# misbehaving pair of agents can't ping-pong forever. A single-agent host never
# trips this — the resolver returns the same agent and the loop exits at once.
MAX_HANDOFF_HOPS = 4

# Fire-and-forget auto-title tasks. Kept in a module-level set so the event loop
# doesn't garbage-collect a task mid-flight (asyncio holds only a weak ref); each
# discards itself on completion.
_auto_title_tasks: set[asyncio.Task] = set()


def _maybe_spawn_auto_title(
    request: Request,
    conversation_id: uuid.UUID,
    owner_id: uuid.UUID | None,
    agent: Agent,
    response: SendMessageResponse,
    needs_title: bool,
) -> None:
    """After a completed turn, kick off titling OFF the request path.

    Opt-in: only runs when the host set ``app.state.chat_auto_title_llm_router``
    (an ``LLMRouter``) — hosts that don't stay unaffected. Skips owner-less
    conversations (domain-owned) and any turn that didn't finish cleanly.
    ``needs_title`` is the pre-turn snapshot of ``conversation.title is None`` so
    we don't even spawn on later turns; the task itself re-checks idempotently."""
    if not needs_title or owner_id is None or response.status != "completed":
        return
    llm_router = getattr(request.app.state, "chat_auto_title_llm_router", None)
    if llm_router is None:
        return
    task = asyncio.create_task(
        maybe_title_conversation(
            conversation_id=conversation_id,
            user_id=owner_id,
            llm_router=llm_router,
            redis=get_redis_client(),
            provider_id=agent.llm_provider_id,
            model=agent.model,
        )
    )
    _auto_title_tasks.add(task)
    task.add_done_callback(_auto_title_tasks.discard)


def _resolver_takes_routing_kwargs(resolver: AgentResolver) -> bool:
    """Whether the host resolver accepts the routing-aware kwargs (see
    ``AgentResolver``)."""
    try:
        params = inspect.signature(resolver).parameters
    except (TypeError, ValueError):
        return False
    if any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return True
    return "query" in params and "io" in params


def _hook_takes_query(hook: Any) -> bool:
    """Whether a host hook accepts the ``query`` keyword."""
    try:
        params = inspect.signature(hook).parameters
    except (TypeError, ValueError):
        return False
    return "query" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _resolve_agent(
    resolver: AgentResolver,
    db: AsyncSession,
    conversation: Conversation,
    *,
    query: str | None = None,
    io: ConversationIO | None = None,
) -> Agent:
    """Call the host resolver with as much context as it accepts."""
    if _resolver_takes_routing_kwargs(resolver):
        return await resolver(db, conversation, query=query, io=io)
    return await resolver(db, conversation)


async def _resuming_agent(
    resolver: AgentResolver,
    db: AsyncSession,
    conversation: Conversation,
    suspended_by: str | None,
    *,
    io: ConversationIO | None = None,
) -> Agent:
    """The agent a turn suspended for approval resumes with: the one that
    suspended it, since the calls are its own and only its tools run them.
    The host may have routed the conversation elsewhere while the approval
    waited (an onboarding reopened, say). Its resolver picks only when that
    agent is gone — with no new user text, so a routing-aware resolver
    returns the sticky agent."""
    if suspended_by:
        agent = await db.scalar(select(Agent).where(Agent.name == suspended_by))
        if agent is not None:
            return agent
    return await _resolve_agent(resolver, db, conversation, io=io)


class _TurnTiming:
    """Wall time of one turn, split by phase, for a single log line. Marks are
    cumulative checkpoints; the line reports each phase's own share."""

    def __init__(self) -> None:
        self._start = self._last = time.perf_counter()
        self._phases: list[tuple[str, float]] = []

    def mark(self, phase: str) -> None:
        now = time.perf_counter()
        self._phases.append((phase, now - self._last))
        self._last = now

    def log(self, conversation_id: uuid.UUID, agent: Agent, status: str) -> None:
        phases = " ".join(f"{name}={spent:.2f}s" for name, spent in self._phases)
        logger.info(
            "chat turn timing — conversation=%s agent=%s status=%s %s total=%.2fs",
            conversation_id,
            agent.name,
            status,
            phases,
            time.perf_counter() - self._start,
        )


@dataclass
class MeteringContext:
    """Passed to the optional ``chat_metering_hook`` after each turn. ``usage``
    carries the turn's token counts once luna-core exposes them (§5.2); until
    then it is ``None``."""

    user_id: uuid.UUID | None
    conversation_id: uuid.UUID
    agent: Agent
    output: Any
    usage: dict | None = None


# --- CRUD ---
@router.post("", response_model=ConversationRead, status_code=status.HTTP_201_CREATED)
async def create(
    payload: ConversationCreate, db: DBSession, user: CurrentUser
) -> ConversationRead:
    conversation = await create_conversation(db, user_id=user.id, title=payload.title)
    return ConversationRead.model_validate(conversation)


@router.get("", response_model=list[ConversationRead])
async def index(
    db: DBSession,
    user: CurrentUser,
    limit: int | None = Query(None, ge=1, le=100),
    offset: int = Query(0, ge=0),
    q: str | None = Query(None, max_length=120),
) -> list[ConversationRead]:
    rows = await list_conversations(db, user_id=user.id, limit=limit, offset=offset, q=q)
    return [ConversationRead.model_validate(c) for c in rows]


@router.get("/{conversation_id}", response_model=ConversationRead)
async def detail(
    conversation_id: uuid.UUID, db: DBSession, user: CurrentUser
) -> ConversationRead:
    conversation = await _get_owned(db, conversation_id, user.id)
    return ConversationRead.model_validate(conversation)


@router.patch("/{conversation_id}", response_model=ConversationRead)
async def update(
    conversation_id: uuid.UUID,
    payload: ConversationUpdate,
    db: DBSession,
    user: CurrentUser,
) -> ConversationRead:
    try:
        conversation = await update_conversation_title(
            db, conversation_id, title=payload.title, user_id=user.id
        )
    except ConversationNotFound as exc:
        raise _not_found(conversation_id) from exc
    return ConversationRead.model_validate(conversation)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete(
    conversation_id: uuid.UUID,
    request: Request,
    db: DBSession,
    redis: RedisClient,
    user: CurrentUser,
) -> Response:
    """Delete a conversation and all its history (cascades). Owner-only.

    If the host registered ``app.state.on_conversation_delete``, it runs first —
    while the messages still exist — so the host can clean up side artifacts (e.g.
    images the chat uploaded) before the cascade removes the rows that point to them.
    """
    try:
        await _get_owned(db, conversation_id, user.id)
        hook = getattr(request.app.state, "on_conversation_delete", None)
        if hook is not None:
            await hook(db, conversation_id, user.id)
        await delete_conversation(db, conversation_id, user_id=user.id)
    except ConversationNotFound as exc:
        raise _not_found(conversation_id) from exc
    # Drop any lingering abort flag for this id so it can't leak to a reused key.
    await redis.delete(abort_key(conversation_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{conversation_id}/messages", response_model=list[ConversationMessageRead]
)
async def messages(
    conversation_id: uuid.UUID, request: Request, db: DBSession, user: CurrentUser
) -> list[ConversationMessageRead]:
    """The conversation's messages as a client reads them: a tool result
    whose tool has a ``client_view`` comes as that view (the model read it
    whole)."""
    try:
        rows = await list_messages(db, conversation_id, user_id=user.id)
    except ConversationNotFound as exc:
        raise _not_found(conversation_id) from exc
    reads = [ConversationMessageRead.model_validate(m) for m in rows]
    runner = getattr(request.app.state, "chat_runner", None)
    registry = getattr(runner, "system_tools", None) or get_default_registry()
    for read, content in zip(reads, history_for_client([r.content for r in reads], registry.get)):
        read.content = content
    return reads


# --- turn (one assistant message) ---
def _refusal(status_code: int, code: str, message: str, **extra: Any) -> HTTPException:
    """A turn refused before it ran. ``detail`` is ``{code, message, ...}``: a
    stable ``code`` the client keys its own wording on (``message`` is the
    English fallback) plus the figures it needs (``limit``, ``count``). Nothing
    of the turn was stored, so the client gives the user their words back."""
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message, **extra}
    )


def _check_turn_size(text: str, attachments: int) -> None:
    limit = settings.chat_max_message_chars
    if len(text) > limit:
        raise _refusal(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "message_too_long",
            f"The message is {len(text)} characters long; the limit is {limit}.",
            limit=limit,
            count=len(text),
        )
    limit = settings.chat_max_attachments
    if attachments > limit:
        raise _refusal(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "too_many_attachments",
            f"The message carries {attachments} attachments; the limit is {limit}.",
            limit=limit,
            count=attachments,
        )


async def _admit_turn(
    request: Request, db: AsyncSession, user: Any, conversation: Conversation
) -> None:
    """Ask the host whether this user may run a turn now (a budget, a rate).

    If the host registered ``app.state.chat_turn_admission`` — an async
    ``(db, user, conversation) -> dict | None`` — a dict refuses the turn:
    ``{"status": <HTTP status>, "code": ..., "message": ..., **figures}``,
    raised like every other refusal (the client words it from the code and
    hands the user their message back). ``None`` admits. A failing hook
    admits too: guarding spend must not take the chat down."""
    hook = getattr(request.app.state, "chat_turn_admission", None)
    if hook is None:
        return
    try:
        verdict = await hook(db, user, conversation)
    except Exception:  # noqa: BLE001
        logger.exception("chat turn admission failed; admitting")
        return
    if verdict:
        verdict = dict(verdict)
        status_code = int(verdict.pop("status", status.HTTP_429_TOO_MANY_REQUESTS))
        raise _refusal(
            status_code, verdict.pop("code"), verdict.pop("message", ""), **verdict
        )


def _turn_in_progress() -> HTTPException:
    return _refusal(
        status.HTTP_409_CONFLICT,
        "turn_in_progress",
        "Another turn of this conversation is still running.",
    )


@router.post("/{conversation_id}/messages", response_model=SendMessageResponse)
async def send(
    conversation_id: uuid.UUID,
    payload: SendMessageRequest,
    request: Request,
    db: DBSession,
    redis: RedisClient,
    user: CurrentUser,
) -> SendMessageResponse:
    """Run one assistant turn over the conversation. Deltas + lifecycle events
    stream on the ``/stream`` WebSocket; this call returns the final output, or
    ``awaiting_approval`` when the turn paused for human tool approval.

    Refused before anything runs or is stored — so the client can hand the
    words back to the user to fix — when the turn is over a cap (422) or
    another turn of this conversation is still running (409); see
    ``_refusal`` for the body."""
    _check_turn_size(payload.new_message, len(payload.attachment_blocks()))
    conversation = await _get_owned(db, conversation_id, user.id)
    await _admit_turn(request, db, user, conversation)
    async with conversation_turn(
        redis, conversation_id, ttl_seconds=settings.chat_turn_lock_seconds, owner_id=user.id
    ) as acquired:
        if not acquired:
            raise _turn_in_progress()
        with usage_context(user_id=user.id, purpose="chat", scope_id=conversation_id):
            return await _send_turn(
                conversation_id, conversation, payload, request, db, redis, user
            )


async def _send_turn(
    conversation_id: uuid.UUID,
    conversation: Conversation,
    payload: SendMessageRequest,
    request: Request,
    db: AsyncSession,
    redis: Any,
    user: Any,
) -> SendMessageResponse:
    """The turn itself, run under the conversation's turn lock."""
    await _forget_stop(redis, conversation_id)
    # Snapshot now (pre-turn), while the row is fresh: whether this conversation
    # still needs an auto-title. Used after the turn to titling off the hot path.
    needs_title = conversation.title is None
    if await count_pending(db, conversation_id) > 0:
        raise _refusal(
            status.HTTP_409_CONFLICT,
            "approvals_pending",
            "The conversation has pending tool approvals; resolve them first.",
        )
    runner = _chat_runner(request)
    resolver = _agent_resolver(request)
    # Where the turn's wall time goes, phase by phase — one log line per turn.
    timing = _TurnTiming()
    # The turn's live channel, up before the agent is even chosen — a
    # routing-aware resolver emits routing_started/routing_decided on it so
    # the client can show the decision phase ahead of the first token.
    io = ConversationIO(db, redis, conversation_id)
    unanswered = await _unanswered_text(db, conversation_id) if payload.answer_last else None
    if payload.answer_last and unanswered is None:
        raise _refusal(
            status.HTTP_409_CONFLICT,
            "nothing_to_answer",
            "The conversation's last message is not an unanswered user message.",
        )
    query = unanswered if payload.answer_last else payload.new_message
    agent = await _resolve_agent(
        resolver, db, conversation, query=query, io=io
    )
    timing.mark("route")

    attachments = payload.attachment_blocks() or None
    try:
        system_prompt = await _augment_system_prompt(
            request, db, conversation, agent, query
        )
        if payload.new_message or attachments:
            turn_context = await _turn_context_block(
                request, db, conversation, agent, query=payload.new_message or None
            )
            if turn_context is not None:
                attachments = [*(attachments or []), turn_context]
        timing.mark("context")
        extra_call_context = await _call_context(request, db, user.id)
        image_resolver = await _image_resolver(
            request, db, conversation, agent, user.id,
            media_ids=payload.attachment_media_ids(),
        )
        timing.mark("prepare")
        result = await runner.send(
            agent=agent,
            conversation_id=conversation_id,
            new_message=None if payload.answer_last else payload.new_message,
            db=db,
            redis=redis,
            system_prompt=system_prompt,
            extra_call_context=extra_call_context,
            attachments=attachments,
            image_resolver=image_resolver,
            context_policy=await _context_policy(request, db, agent),
        )
        timing.mark("run")
        first_agent = agent
        agent, result = await _follow_handoffs(
            db, request, conversation, redis, user.id, agent, result,
            query=query,
        )
        if agent.id != first_agent.id:
            timing.mark("handoff")
    except AbortSignalError:
        timing.log(conversation_id, agent, "aborted")
        return await _stopped_response(db, redis, conversation_id)
    if payload.answer_last:
        await _mark_answered(db, conversation_id)
    response = await _turn_response(db, request, conversation_id, agent, user.id, result)
    timing.mark("respond")
    timing.log(conversation_id, agent, response.status)
    _maybe_spawn_auto_title(
        request, conversation_id, conversation.user_id, agent, response, needs_title
    )
    return response


@router.post("/{conversation_id}/abort", status_code=status.HTTP_202_ACCEPTED)
async def abort_turn(
    conversation_id: uuid.UUID,
    db: DBSession,
    redis: RedisClient,
    user: CurrentUser,
) -> dict[str, str]:
    """Stop the conversation's in-flight turn. Sets the abort flag the streaming
    provider checks before each chunk: it stops reading the LLM stream (no more
    tokens burned), persists whatever streamed as a partial message, and the
    blocking ``/messages`` call returns ``status="aborted"``. A no-op if nothing
    is running."""
    await _get_owned(db, conversation_id, user.id)
    await redis.set(
        abort_key(conversation_id), "1", ex=settings.run_abort_key_ttl_seconds
    )
    return {"status": "aborting"}


@router.get("/{conversation_id}/turn", response_model=ConversationTurnRead)
async def turn_state(
    conversation_id: uuid.UUID,
    db: DBSession,
    redis: RedisClient,
    user: CurrentUser,
) -> ConversationTurnRead:
    """Whether a turn of this conversation is running. A client whose turn
    request died without an answer asks this: the turn may still be running
    on the server (its reply streaming on ``/stream``, ``turn_ended`` when it
    is over), or it never started, or it already ended."""
    await _get_owned(db, conversation_id, user.id)
    return ConversationTurnRead(running=await turn_running(redis, conversation_id))


@router.get(
    "/{conversation_id}/tool-approvals",
    response_model=list[ToolApprovalRead],
)
async def tool_approvals(
    conversation_id: uuid.UUID,
    db: DBSession,
    user: CurrentUser,
    status_filter: str | None = None,
) -> list[ToolApprovalRead]:
    """List this conversation's tool approvals (default: all). The frontend
    fetches ``status=pending`` on load so the approve/reject buttons survive a
    page reload, independent of the live WebSocket."""
    await _get_owned(db, conversation_id, user.id)
    rows = await list_approvals(db, conversation_id, status=status_filter)
    return [ToolApprovalRead.model_validate(r) for r in rows]


@router.post(
    "/{conversation_id}/tool-approvals/{approval_id}/decision",
    response_model=SendMessageResponse,
)
async def decide_tool_approval(
    conversation_id: uuid.UUID,
    approval_id: uuid.UUID,
    payload: ToolApprovalDecision,
    request: Request,
    db: DBSession,
    redis: RedisClient,
    user: CurrentUser,
) -> SendMessageResponse:
    """Approve or reject a pending tool call. When the last pending approval of
    the turn is resolved, the turn resumes in-request: the decided tools run and
    the LLM is re-invoked (unless the whole turn was rejected with no reason).

    A rejection carrying a reason also rejects the turn's remaining gated calls
    with that same reason (see ``reject_pending_with_reason``), so correcting one
    call of a multi-call plan resumes the turn instead of stalling on siblings.
    Refused like a send while another turn runs, or when the reason is over
    the message cap."""
    _check_turn_size(payload.reason or "", 0)
    conversation = await _get_owned(db, conversation_id, user.id)
    await _admit_turn(request, db, user, conversation)
    async with conversation_turn(
        redis, conversation_id, ttl_seconds=settings.chat_turn_lock_seconds, owner_id=user.id
    ) as acquired:
        if not acquired:
            raise _turn_in_progress()
        with usage_context(user_id=user.id, purpose="chat", scope_id=conversation_id):
            return await _decide_and_resume(
                conversation_id, conversation, approval_id, payload, request, db, redis, user
            )


@router.post(
    "/{conversation_id}/tool-approvals/approve-all",
    response_model=SendMessageResponse,
)
async def approve_tool_approvals(
    conversation_id: uuid.UUID,
    payload: ToolApprovalBulkApprove,
    request: Request,
    db: DBSession,
    redis: RedisClient,
    user: CurrentUser,
) -> SendMessageResponse:
    """Approve several pending calls of the suspended turn in one go. Same as
    approving each one, but in one statement — a failure can't leave half of
    them approved — and the turn resumes once. Ids already resolved are skipped; when
    none of them was still pending, 409 like a double tap on one card."""
    conversation = await _get_owned(db, conversation_id, user.id)
    await _admit_turn(request, db, user, conversation)
    async with conversation_turn(
        redis, conversation_id, ttl_seconds=settings.chat_turn_lock_seconds, owner_id=user.id
    ) as acquired:
        if not acquired:
            raise _turn_in_progress()
        with usage_context(user_id=user.id, purpose="chat", scope_id=conversation_id):
            needs_title = conversation.title is None  # pre-resume snapshot (see send())
            approved = await approve_many(
                db, conversation_id, payload.approval_ids, resolved_by=user.id
            )
            if not approved:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="approvals already resolved",
                )
            return await _wait_or_resume(
                conversation_id, conversation, approved[0].agent_name, needs_title,
                request, db, redis, user,
            )


async def _decide_and_resume(
    conversation_id: uuid.UUID,
    conversation: Conversation,
    approval_id: uuid.UUID,
    payload: ToolApprovalDecision,
    request: Request,
    db: AsyncSession,
    redis: Any,
    user: Any,
) -> SendMessageResponse:
    """Record the decision and resume the turn, under the turn lock."""
    needs_title = conversation.title is None  # pre-resume snapshot (see send())
    approval = await get_approval(db, approval_id)
    if approval.conversation_id != conversation_id:
        raise _approval_not_found(approval_id)
    try:
        await decide(
            db,
            approval_id,
            decision=payload.decision,
            reason=payload.reason,
            resolved_by=user.id,
            tool_input=payload.tool_input,
        )
    except ToolApprovalNotFound as exc:
        raise _approval_not_found(approval_id) from exc
    except ToolApprovalNotPending as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="approval already resolved",
        ) from exc

    # A correction is about the plan, not about the single call it was typed
    # under: reject the turn's remaining gated calls with the same reason so the
    # turn resumes now and the LLM re-proposes with the correction in hand.
    if should_cascade_rejection(payload.decision, payload.reason):
        await reject_pending_with_reason(
            db,
            conversation_id,
            reason=payload.reason or "",
            resolved_by=user.id,
        )

    return await _wait_or_resume(
        conversation_id, conversation, approval.agent_name, needs_title, request, db, redis, user
    )


async def _wait_or_resume(
    conversation_id: uuid.UUID,
    conversation: Conversation,
    agent_name: str | None,
    needs_title: bool,
    request: Request,
    db: AsyncSession,
    redis: Any,
    user: Any,
) -> SendMessageResponse:
    """After a decision: keep the turn parked while any of its calls is still
    undecided, else resume it (the decided tools run, the LLM continues)."""
    # More approvals of this turn still pending → keep waiting.
    if await count_pending(db, conversation_id) > 0:
        pending = await list_approvals(
            db, conversation_id, status=ToolApprovalStatus.pending.value
        )
        return SendMessageResponse(
            conversation_id=conversation_id,
            status="awaiting_approval",
            pending=[ToolApprovalRead.model_validate(p) for p in pending],
        )

    # All resolved → resume the turn.
    await _forget_stop(redis, conversation_id)
    runner = _chat_runner(request)
    agent = await _resuming_agent(
        _agent_resolver(request), db, conversation, agent_name,
        io=ConversationIO(db, redis, conversation_id),
    )
    # The resumed call gets the same host context a fresh turn gets (date,
    # place, memory, the card a linked conversation is about): the model's
    # closing message after an approval must not forget where it is. ``None``
    # query, as on a handoff — the provider decides what it needs it for.
    try:
        result = await runner.resume(
            agent=agent,
            conversation_id=conversation_id,
            db=db,
            redis=redis,
            system_prompt=await _augment_system_prompt(
                request, db, conversation, agent, None
            ),
            extra_call_context=await _call_context(request, db, user.id),
            image_resolver=await _image_resolver(
                request, db, conversation, agent, user.id
            ),
            context_policy=await _context_policy(request, db, agent),
        )
        agent, result = await _follow_handoffs(
            db, request, conversation, redis, user.id, agent, result
        )
    except AbortSignalError:
        return await _stopped_response(db, redis, conversation_id)
    response = await _turn_response(db, request, conversation_id, agent, user.id, result)
    _maybe_spawn_auto_title(
        request, conversation_id, conversation.user_id, agent, response, needs_title
    )
    return response


# --- live stream ---
_ws_manager: WebSocketManager | None = None


def get_ws_manager() -> WebSocketManager:
    """Lazily-built manager keyed by ``conversation_id``. ConversationIO
    publishes turn events on ``run_event_channel(conversation_id)`` (the default
    ``channel_fn``).

    A chat timeline rehydrates from its persisted messages + the live delta
    stream — but the assistant row is only persisted at the END of a turn, so
    a client that reconnects mid-stream (network blip, app foregrounded) used
    to lose the prefix it had already painted and every delta until the next
    ``agent_message_started``. The providers write each in-flight turn's
    chunks to the same per-scope stream cache the flow engine uses (the chat
    path's ``run_id`` IS the conversation id), so the runs channel's snapshot
    builder serves here unchanged: on connect the client first receives the
    in-flight chunks as synthetic delta frames with deterministic ids, then
    the live stream, and dedupes any overlap by id."""
    global _ws_manager
    if _ws_manager is None:
        redis_client = get_redis_client()
        _ws_manager = WebSocketManager(
            redis_client,
            snapshot_fn=lambda conversation_id: build_run_stream_snapshot(
                redis_client, conversation_id
            ),
        )
    return _ws_manager


def _user_from_token(token: str | None) -> uuid.UUID | None:
    """Decode an access token (passed as a WS query param, since browsers can't
    set WebSocket headers) → the user id, or None if missing/invalid/expired."""
    if not token:
        return None
    try:
        payload = decode_access_token(token)
    except jwt.InvalidTokenError:  # covers expired (ExpiredSignatureError subclass)
        return None
    sub = payload.get("sub")
    try:
        return uuid.UUID(sub) if sub else None
    except (ValueError, TypeError):
        return None


@router.websocket("/{conversation_id}/stream")
async def stream(
    websocket: WebSocket,
    conversation_id: uuid.UUID,
    token: str | None = None,
) -> None:
    # Authenticate the socket: a valid access token whose user owns this
    # conversation. Reject before accepting otherwise (the stream is per-user).
    user_id = _user_from_token(token)
    if user_id is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    async with AsyncSessionLocal() as db:
        try:
            await get_conversation(db, conversation_id, user_id=user_id)
        except ConversationNotFound:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
    await get_ws_manager().connect(conversation_id, websocket)


# --- helpers ---
async def _call_context(request: Request, db: Any, user_id: uuid.UUID) -> dict[str, Any]:
    """What every tool handler and model call of a chat turn is told about the caller.

    The user's timezone comes from the host's optional
    ``app.state.user_timezone_provider`` — an async ``(db, user_id) -> str | None``
    giving an IANA name. Providers with anything tied to local time (the Claude
    CLI's own date note, a web search's location) follow it; left to the server's
    clock, an evening turn is told that today is already tomorrow. A failing hook
    never breaks the turn."""
    context: dict[str, Any] = {"user_id": str(user_id)}
    hook = getattr(request.app.state, "user_timezone_provider", None)
    if hook is not None:
        try:
            tz = await hook(db, user_id)
        except Exception:  # noqa: BLE001 — a timezone lookup must never break a turn
            tz = None
        if tz:
            context["timezone"] = tz
    return context


async def _augment_system_prompt(
    request: Request,
    db: AsyncSession,
    conversation: Conversation,
    agent: Agent,
    query: str | None,
) -> str | None:
    """Build the turn's system prompt, optionally enriched by a host RAG hook.

    If the host registered ``app.state.chat_context_provider`` — an async
    ``(db, conversation, agent, query) -> str | None`` — it is consulted on every
    turn (``query`` is ``None`` when the turn has no new user text, e.g. a handoff
    or image-only turn) and its returned text is appended to the agent's
    instructions, so context (the current date/time, the user's relevant past
    cases, …) is injected automatically rather than relying on the model to call a
    tool. Hosts without the hook are unaffected; failures never break the turn."""
    base = agent.instructions or None
    provider = getattr(request.app.state, "chat_context_provider", None)
    if provider is None:
        return base
    try:
        extra = await provider(db, conversation, agent, query)
    except Exception:  # noqa: BLE001 — context augmentation must never break a turn
        extra = None
    if not extra:
        return base
    return f"{base}{SYSTEM_CONTEXT_SPLIT}{extra}" if base else extra


async def _turn_context_block(
    request: Request,
    db: AsyncSession,
    conversation: Conversation,
    agent: Agent,
    *,
    query: str | None = None,
) -> dict[str, Any] | None:
    """Host context that belongs to THIS user turn rather than to the system
    prompt — facts that change on every turn, like the current time, or that
    depend on what the user just wrote (records it points at, recall keyed by
    its words).

    If the host registered ``app.state.chat_turn_context_provider`` — an async
    ``(db, conversation, agent[, *, query]) -> str | None`` — its text rides the
    new user turn as a ``context`` block: providers render it to the model as
    text, it is persisted with the turn (so history stays append-only), and
    clients do not show it as something the user wrote. Kept out of the system
    prompt so a per-turn value does not change the prompt prefix every earlier
    turn is cached behind. ``query`` (the turn's text) is passed only to a hook
    that accepts it. Failures never break the turn."""
    provider = getattr(request.app.state, "chat_turn_context_provider", None)
    if provider is None:
        return None
    try:
        if _hook_takes_query(provider):
            text = await provider(db, conversation, agent, query=query)
        else:
            text = await provider(db, conversation, agent)
    except Exception:  # noqa: BLE001 — context must never break a turn
        return None
    return {"type": "context", "context": text} if text else None


async def _follow_handoffs(
    db: AsyncSession,
    request: Request,
    conversation: Conversation,
    redis: Any,
    user_id: uuid.UUID,
    agent: Agent,
    result: Any,
    query: str | None = None,
) -> tuple[Agent, Any]:
    """Continue the request under a new agent while the resolver keeps changing.

    A turn can hand the conversation off (the terminal transfer tool flips the
    host's routing); we re-consult the resolver and, if the active agent changed,
    run it on the existing history with no new user message so the now-active
    agent answers in the same request. Stops when the agent stabilises, the turn
    suspends for approval, or the hop cap is hit.

    Each continuation turn gets the handoff preamble: the receiving agent's
    transcript ends with the *previous* agent's transfer call, and without an
    explicit "you are the new agent now — carry on with the pending request"
    models routinely keep narrating the old agent's voice ("I'll pass you to
    the doctor") instead of answering. It rides the system prompt, or — for a
    model that reads a system preamble as background — the hop's stored note,
    which keeps the system prompt every later turn is cached behind."""
    runner = _chat_runner(request)
    resolver = _agent_resolver(request)
    io = ConversationIO(db, redis, conversation.id) if redis is not None else None
    hops = 0
    while not isinstance(result, SuspendedForApproval) and hops < MAX_HANDOFF_HOPS:
        next_agent = await _resolve_agent(
            resolver, db, conversation, query=query, io=io
        )
        if next_agent.id == agent.id:
            break
        await _emit_routing_decided(io, from_agent=agent, to_agent=next_agent)
        system_prompt = await _augment_system_prompt(
            request, db, conversation, next_agent, query
        )
        preamble = handoff_preamble(next_agent)
        nudged = await _reads_preamble_as_background(db, next_agent)
        if not nudged:
            system_prompt = (
                f"{system_prompt}\n\n{preamble}" if system_prompt else preamble
            )
        since = await _last_sequence(db, conversation.id) if nudged else None
        # A model that reads the note gets the preamble in it, with its own
        # turn context — the user's message carries the one built for the
        # agent that took it, and the host's per-turn blocks differ by agent
        # (a doctor's case, the grow's moving state). The note is stored as the
        # hop's context (clients show none): the system prompt stays the one
        # every later turn sends, and the history the next turn reads is the
        # one this hop sent — both are cached prefixes.
        context = (
            await _turn_context_block(request, db, conversation, next_agent, query=query)
            if nudged else None
        )

        def _note(again: bool = False) -> str:
            parts = [context["context"]] if context else []
            parts += [preamble, handoff_note(next_agent, again=again)]
            return "\n\n".join(parts)

        try:
            next_result = await runner.send(
                agent=next_agent,
                conversation_id=conversation.id,
                new_message=None,
                db=db,
                redis=redis,
                system_prompt=system_prompt,
                extra_call_context=await _call_context(request, db, user_id),
                image_resolver=await _image_resolver(
                    request, db, conversation, next_agent, user_id
                ),
                context_policy=await _context_policy(request, db, next_agent),
                **({"trailing_note": _note()} if nudged else {}),
            )
            # A continuation that wrote nothing and called nothing leaves the
            # grower looking at the previous agent's goodbye: once more.
            if (nudged and not isinstance(next_result, SuspendedForApproval)
                    and await _said_nothing(db, conversation.id, since)):
                logger.warning(
                    "handoff hop to %s said nothing in conversation %s; retrying once",
                    next_agent.name, conversation.id,
                )
                next_result = await runner.send(
                    agent=next_agent,
                    conversation_id=conversation.id,
                    new_message=None,
                    db=db,
                    redis=redis,
                    system_prompt=system_prompt,
                    extra_call_context=await _call_context(request, db, user_id),
                    image_resolver=await _image_resolver(
                        request, db, conversation, next_agent, user_id
                    ),
                    context_policy=await _context_policy(request, db, next_agent),
                    trailing_note=_note(again=True),
                )
        except AbortSignalError:
            raise  # The user stopped the turn, whoever was answering it.
        except Exception:  # noqa: BLE001 — the turn before it is saved; a failed hop is not a failed send
            # The user's message and the last agent's reply are already in the
            # conversation, and the new agent holds it for the next message:
            # the request answers with what was said, never «send failed».
            logger.exception(
                "handoff hop to %s failed in conversation %s", next_agent.name, conversation.id
            )
            if db is not None and not db.is_active:
                await db.rollback()
            break
        agent, result = next_agent, next_result
        hops += 1
    return agent, result


# Provider kinds whose models act on the handoff preamble in the system
# prompt alone (Claude does); any other gets the note as the input's last
# message too.
_PREAMBLE_ENOUGH = frozenset({"anthropic", "claude_cli"})


async def _reads_preamble_as_background(db: AsyncSession | None, agent: Agent) -> bool:
    """Whether this agent's model needs the handoff note as a message: an
    OpenAI-compatible one does. False when it cannot be told (no session, no
    provider) — the continuation then runs as it always has."""
    provider_id = getattr(agent, "llm_provider_id", None)
    if db is None or provider_id is None:
        return False
    try:
        from luna_core.models.llm_provider import LLMProvider

        kind = await db.scalar(select(LLMProvider.kind).where(LLMProvider.id == provider_id))
    except Exception:  # noqa: BLE001 — a lookup that fails changes nothing
        logger.warning("could not read the provider kind of %s", getattr(agent, "name", "?"), exc_info=True)
        return False
    return kind is not None and kind not in _PREAMBLE_ENOUGH


async def _forget_stop(redis: Any, conversation_id: uuid.UUID) -> None:
    """Drop the stop a finished turn left behind (its key outlives it), first
    thing in a turn: one asked from here on is for this turn, the agent still
    being chosen included."""
    await redis.delete(abort_key(conversation_id))


async def _stopped_response(
    db: AsyncSession, redis: Any, conversation_id: uuid.UUID
) -> SendMessageResponse:
    """The user stopped the turn: settle what it left and say so."""
    await _forget_stop(redis, conversation_id)
    await close_stopped_turn(db, conversation_id)
    return SendMessageResponse(conversation_id=conversation_id, status="aborted")


async def _mark_answered(db: AsyncSession, conversation_id: uuid.UUID) -> None:
    row = await last_user_message(db, conversation_id)
    if row is not None and row.stopped:
        row.stopped = False
        await db.commit()


async def _unanswered_text(db: AsyncSession | None, conversation_id: uuid.UUID) -> str | None:
    """The words of the user's last message when it still waits for an answer:
    they stopped the turn before it said anything, however far it had got, or
    nothing at all came after it. None otherwise."""
    if db is None:
        return None
    row = await last_user_message(db, conversation_id)
    if row is None or not (row.stopped or row.sequence == await _last_sequence(db, conversation_id)):
        return None
    words = " ".join(
        str(b.get("text") or "") for b in row.content if isinstance(b, dict) and b.get("type") == "text"
    ).strip()
    return words or "(media)"


async def _last_sequence(db: AsyncSession | None, conversation_id: uuid.UUID) -> int | None:
    if db is None:
        return None
    from sqlalchemy import func

    from luna_core.models.conversation import ConversationMessage

    return await db.scalar(
        select(func.max(ConversationMessage.sequence)).where(
            ConversationMessage.conversation_id == conversation_id
        )
    )


async def _said_nothing(db: AsyncSession | None, conversation_id: uuid.UUID, since: int | None) -> bool:
    """Whether the assistant messages stored after ``since`` hold no words and
    no tool call — a turn that ended in silence."""
    if db is None or since is None:
        return False
    from luna_core.models.conversation import ConversationMessage, ConversationMessageRole

    rows = (await db.execute(
        select(ConversationMessage.content).where(
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.sequence > since,
            ConversationMessage.role == ConversationMessageRole.assistant,
        )
    )).scalars().all()
    for content in rows:
        for block in content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                return False
            if block.get("type") == "text" and str(block.get("text") or "").strip():
                return False
    return True


async def _emit_routing_decided(
    io: ConversationIO | None, *, from_agent: Agent, to_agent: Agent
) -> None:
    """Broadcast a handoff on the conversation's live channel — the client's
    cue to switch the speaking identity before the new agent's first token.
    Best-effort: the event is UI sugar and must never cost the user the turn."""
    if io is None:
        return
    try:
        await io.emit(
            RunEventType.routing_decided,
            node_id=ROUTING_NODE,
            payload={
                "agent_name": to_agent.name,
                "from_agent": from_agent.name,
                "trigger": "handoff",
            },
        )
    except Exception:  # noqa: BLE001 — see docstring
        logger.exception("routing_decided emit failed for %s", io.scope_id)


async def _turn_response(
    db: AsyncSession,
    request: Request,
    conversation_id: uuid.UUID,
    agent: Agent,
    user_id: uuid.UUID,
    result: Any,
) -> SendMessageResponse:
    """Map a runner result to the API response. A suspended turn becomes
    ``awaiting_approval`` with the pending calls and fires the optional
    suspended hook; a finished turn becomes ``completed`` and fires the
    optional metering hook."""
    if isinstance(result, SuspendedForApproval):
        pending = await list_approvals(
            db, conversation_id, status=ToolApprovalStatus.pending.value
        )
        suspended_hook = getattr(request.app.state, "chat_suspended_hook", None)
        if suspended_hook is not None:
            try:
                await suspended_hook(
                    MeteringContext(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        agent=agent,
                        output=result,
                    )
                )
            except Exception:  # noqa: BLE001 — the paused turn is answered regardless
                logger.exception("chat_suspended_hook failed for %s", conversation_id)
        return SendMessageResponse(
            conversation_id=conversation_id,
            status="awaiting_approval",
            pending=[ToolApprovalRead.model_validate(p) for p in pending],
        )

    hook = getattr(request.app.state, "chat_metering_hook", None)
    if hook is not None:
        await hook(
            MeteringContext(
                user_id=user_id,
                conversation_id=conversation_id,
                agent=agent,
                output=result,
            )
        )
    return SendMessageResponse(
        conversation_id=conversation_id, status="completed", output=result
    )


def _approval_not_found(approval_id: uuid.UUID) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"tool approval {approval_id} not found",
    )


async def _get_owned(
    db: AsyncSession, conversation_id: uuid.UUID, user_id: uuid.UUID
) -> Conversation:
    try:
        return await get_conversation(db, conversation_id, user_id=user_id)
    except ConversationNotFound as exc:
        raise _not_found(conversation_id) from exc


def _not_found(conversation_id: uuid.UUID) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"conversation {conversation_id} not found",
    )


async def _image_resolver(
    request: Request,
    db: AsyncSession,
    conversation: Conversation,
    agent: Agent,
    user_id: uuid.UUID,
    media_ids: list[uuid.UUID] | None = None,
) -> Any | None:
    """Per-agent image resolver from the optional host hook
    ``app.state.chat_image_resolver_factory``. The host decides whether THIS agent
    should see attached photos inline (vision-capable models) and how to scope them
    (e.g. only the latest turn's); a text-only agent gets ``None`` and keeps reading
    the ``[image attached: …]`` notes. No hook ⇒ ``None`` ⇒ unchanged behaviour.

    ``media_ids`` are the photos on the message being sent in THIS request. The
    resolver is built before the runner persists that message, so a host that
    scopes by "the latest stored user turn" would otherwise miss them (a fresh
    conversation: none; a later turn: the previous photos). Hosts whose factory
    accepts a ``media_ids`` keyword get them; older 4-argument factories are
    called as before."""
    factory = getattr(request.app.state, "chat_image_resolver_factory", None)
    if factory is None:
        return None
    if media_ids and _accepts_media_ids(factory):
        return await factory(db, user_id, agent, conversation, media_ids=media_ids)
    return await factory(db, user_id, agent, conversation)


def _accepts_media_ids(factory: Any) -> bool:
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return False
    return "media_ids" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _context_policy(
    request: Request, db: AsyncSession, agent: Agent
) -> ContextPolicy | None:
    """How much history ``agent``'s calls may carry (see
    ``luna_core.llm.context``). If the host registered
    ``app.state.chat_context_policy`` — an async ``(db, agent) ->
    ContextPolicy | None`` — it decides per agent (its model's price tier, its
    window); no hook ⇒ the history is sent whole, as before. Failures never
    break the turn."""
    hook = getattr(request.app.state, "chat_context_policy", None)
    if hook is None:
        return None
    try:
        return await hook(db, agent)
    except Exception:  # noqa: BLE001 — a policy must never break a turn
        logger.warning("chat_context_policy failed for %s", agent.name, exc_info=True)
        return None


def _chat_runner(request: Request) -> ChatRunner:
    runner = getattr(request.app.state, "chat_runner", None)
    if runner is None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="chat is not configured on this host (app.state.chat_runner)",
        )
    return runner


def _agent_resolver(request: Request) -> AgentResolver:
    resolver = getattr(request.app.state, "chat_agent_resolver", None)
    if resolver is None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="chat is not configured (app.state.chat_agent_resolver)",
        )
    return resolver
