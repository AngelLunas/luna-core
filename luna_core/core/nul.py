"""The null character, which Postgres takes in no text and no JSON."""
from __future__ import annotations

import json
from typing import Any


def without_nul(value: Any) -> Any:
    """``value`` with no null character in any of its strings, keys included."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {without_nul(k): without_nul(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_nul(v) for v in value]
    return value


def json_for_db(value: Any) -> str:
    """A JSON column's text. A model may write a null character inside a tool
    call, and one is enough for the whole message to be refused and its turn lost."""
    text = json.dumps(value)
    # The escape may also be a backslash someone typed: only a real one changes anything.
    return json.dumps(without_nul(value)) if "\\u0000" in text else text
