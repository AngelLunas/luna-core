"""What a client may read of a system tool's result.

A tool may carry a ``client_view`` (see ``SystemTool``): the model reads its
result whole, while a client — the live stream's ``tool_result`` preview, the
conversation's history — reads what the view makes of it. A view that fails
hands the client nothing, never the whole.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from luna_core.mcp.system_tools.registry import SystemTool

logger = logging.getLogger(__name__)


def for_client(tool: SystemTool | None, content: Any) -> Any:
    """``content`` as a client may read it: through the tool's view when it
    has one, as it is otherwise."""
    if tool is None or tool.client_view is None:
        return content
    try:
        return tool.client_view(content)
    except Exception:  # noqa: BLE001 — a broken view withholds, it never leaks
        logger.warning("client view of %s failed; the client reads nothing", tool.name, exc_info=True)
        return ""


def history_for_client(
    contents: list[Any], tool_named: Callable[[str], SystemTool | None]
) -> list[Any]:
    """The content of each message of one conversation, in order, with every
    ``tool_result`` of a tool that has a view replaced by what the view makes
    of it. A result is matched to its tool by the ``tool_use`` block of an
    earlier message that carries its id; one whose call is not in the
    listing stays as it is (nothing names its tool)."""
    names: dict[str, str] = {}
    out: list[Any] = []
    for content in contents:
        if not isinstance(content, list):
            out.append(content)
            continue
        blocks: list[Any] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id"):
                names[str(block["id"])] = str(block.get("name") or "")
            if isinstance(block, dict) and block.get("type") == "tool_result":
                tool = tool_named(names.get(str(block.get("tool_use_id") or ""), ""))
                if tool is not None and tool.client_view is not None:
                    block = {**block, "content": for_client(tool, block.get("content"))}
            blocks.append(block)
        out.append(blocks)
    return out


__all__ = ["for_client", "history_for_client"]
