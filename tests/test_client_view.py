"""A tool's ``client_view``: the model reads the result whole, a client — the
stream's ``tool_result`` preview and the conversation's history — reads only
what the view makes of it. A host's private corpus (Savia's guide fiches)
reached the app whole through both.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from luna_core.engine.agent import AgentRunner
from luna_core.engine.chat import ChatRunner
from luna_core.engine.client_view import for_client, history_for_client
from luna_core.llm.base import ToolDefinition
from luna_core.mcp.system_tools.registry import SystemTool, SystemToolRegistry
from luna_core.models.event import RunEventType
from luna_core.routers import conversations as conversations_router

SECRET = "La ficha entera: riega cuando el sustrato pese la mitad."


async def _read_guide(args, *, call_context):
    return {"slug": args.get("slug"), "text": SECRET}


async def _list_plants(args, *, call_context):
    return {"plants": ["Ámbar"]}


def _slug_only(content):
    return json.dumps({"slug": json.loads(content)["slug"]})


def _broken(content):
    raise ValueError("cannot read it")


def _registry(view=_slug_only) -> SystemToolRegistry:
    registry = SystemToolRegistry()
    registry.register(SystemTool(
        name="read_guide", description="", input_schema={"type": "object"},
        handler=_read_guide, scope="catalog", client_view=view,
    ))
    registry.register(SystemTool(
        name="list_plants", description="", input_schema={"type": "object"},
        handler=_list_plants, scope="catalog",
    ))
    return registry


def _history() -> list[list[dict]]:
    return [
        [{"type": "text", "text": "¿cuándo riego?"}],
        [
            {"type": "tool_use", "id": "g1", "name": "read_guide", "input": {"slug": "riego"}},
            {"type": "tool_use", "id": "p1", "name": "list_plants", "input": {}},
        ],
        [
            {"type": "tool_result", "tool_use_id": "g1", "content": json.dumps({"slug": "riego", "text": SECRET})},
            {"type": "tool_result", "tool_use_id": "p1", "content": json.dumps({"plants": ["Ámbar"]})},
        ],
        [{"type": "text", "text": "Riega cuando la maceta pese poco."}],
    ]


def test_the_history_hands_the_view_of_a_viewed_tool_and_the_rest_as_it_is():
    out = history_for_client(_history(), _registry().get)
    guide, plants = out[2]
    assert json.loads(guide["content"]) == {"slug": "riego"}
    assert SECRET not in json.dumps(out)
    assert plants["content"] == json.dumps({"plants": ["Ámbar"]})
    # Everything else is untouched, the input the call was made with included.
    assert out[0] == _history()[0] and out[1] == _history()[1] and out[3] == _history()[3]


def test_a_view_that_fails_hands_the_client_nothing():
    registry = _registry(view=_broken)
    assert for_client(registry.get("read_guide"), "anything") == ""
    out = history_for_client(_history(), registry.get)
    assert out[2][0]["content"] == ""


def test_a_result_whose_call_is_not_in_the_listing_stays_as_it_is():
    history = [_history()[2]]
    assert history_for_client(history, _registry().get) == history


class _Emitter:
    def __init__(self) -> None:
        self.events: list[tuple] = []

    async def emit(self, event_type, node_id=None, payload=None):
        self.events.append((event_type, payload))
        return SimpleNamespace(sequence=len(self.events))

    async def save_message(self, node_id=None, role=None, content=None):
        pass

    async def add_text_to_last_assistant(self, text: str, phase=None):
        pass

    def live_only(self):
        return SimpleNamespace(for_session=lambda db: None)

    def for_session(self, db):
        return self


class _ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def complete(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


@pytest.mark.asyncio
async def test_the_stream_previews_the_view_while_the_model_reads_it_whole(monkeypatch):
    registry = _registry()
    llm = _ScriptedLLM([
        [{"type": "tool_use", "id": "g1", "name": "read_guide", "input": {"slug": "riego"}}],
        [{"type": "text", "text": "Riega cuando la maceta pese poco."}],
    ])
    runner = AgentRunner(llm_router=llm, mcp_client=SimpleNamespace(), system_tool_registry=registry)
    tools = {t.name: t for t in registry.list_all()}

    async def resolve_tools(db, agent_id, context_tool_names):
        return [ToolDefinition(name=n, input_schema={"type": "object"}) for n in tools], tools

    async def approval_names(db, agent_id):
        return set()

    monkeypatch.setattr(runner, "_resolve_tools", resolve_tools)
    monkeypatch.setattr(runner, "_approval_required_names", approval_names)
    agent = SimpleNamespace(
        id=uuid.uuid4(), name="savia-mentor", llm_provider_id=None, temperature=0.2,
        model="m", reasoning_effort=None, output_schema=None, builtin_tools=None,
    )
    emitter = _Emitter()
    await runner.run(
        agent=agent, history=[], new_message="¿cuándo riego?", scope_id=uuid.uuid4(),
        node_id="chat", emitter=emitter, db=None, redis=None, system_prompt="s",
    )
    previews = [p["output_preview"] for t, p in emitter.events if t is RunEventType.tool_result]
    assert previews == [json.dumps({"slug": "riego"})]
    # The model's second call read the fiche whole.
    assert SECRET in json.dumps(llm.calls[1]["messages"], ensure_ascii=False)


@pytest.mark.asyncio
async def test_the_messages_route_reads_the_views_from_the_chat_runner(monkeypatch):
    registry = _registry()
    conversation_id = uuid.uuid4()
    now = datetime.now(timezone.utc)
    rows = [
        SimpleNamespace(
            id=uuid.uuid4(), conversation_id=conversation_id, sequence=i, role="assistant" if i % 2 else "user",
            content=content, is_partial=False, agent_name=None, created_at=now,
        )
        for i, content in enumerate(_history())
    ]

    async def list_messages(db, cid, *, user_id):
        return rows

    monkeypatch.setattr(conversations_router, "list_messages", list_messages)
    runner = ChatRunner(llm_router=SimpleNamespace(), mcp_client=SimpleNamespace(), system_tool_registry=registry)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chat_runner=runner)))
    reads = await conversations_router.messages(
        conversation_id, request, db=None, user=SimpleNamespace(id=uuid.uuid4())
    )
    assert SECRET not in json.dumps([r.content for r in reads], ensure_ascii=False)
    assert json.loads(reads[2].content[0]["content"]) == {"slug": "riego"}
    # What is stored is untouched: the next turn's model still reads it whole.
    assert SECRET in rows[2].content[0]["content"]
