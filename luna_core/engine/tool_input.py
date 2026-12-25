"""A tool call's input read against its schema, before anything acts on it.

Models sometimes send a list or an object as JSON *text* — mostly when the
value is large and nested. Text that parses is decoded in place, and so is
text whose only fault is a bare word where a string goes; text that still
does not parse cannot run, and naming the field, the line and the column lets
the model fix it in one more call.
"""
from __future__ import annotations

import json
from typing import Any

_KINDS: dict[str, type] = {"array": list, "object": dict}
_LITERALS = ("true", "false", "null")


def _quote_bare_words(text: str) -> str:
    """The text with each bare word outside a string quoted — ``"type":
    checkpoint`` → ``"type": "checkpoint"``. A bare word in JSON can only
    have meant a string; ``true``, ``false``, ``null`` and numbers stay."""
    out: list[str] = []
    i, in_string, n = 0, False, len(text)
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] in "_-"):
                j += 1
            word = text[i:j]
            out.append(word if word in _LITERALS else json.dumps(word))
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _loads(text: str) -> Any:
    """JSON text decoded; failing that, decoded once more with its bare words
    quoted (a model writes an enum value without quotes now and then), and
    the first error kept when even that does not parse."""
    try:
        return json.loads(text)
    except ValueError as first:
        try:
            return json.loads(_quote_bare_words(text))
        except ValueError:
            raise first from None


def _structured_kind(schema: dict[str, Any]) -> str | None:
    kind = (schema or {}).get("type")
    if isinstance(kind, list):
        found = [k for k in kind if k in _KINDS]
        return found[0] if len(found) == 1 else None
    return kind if kind in _KINDS else None


def _walk(value: Any, schema: dict[str, Any], path: str, problems: list[str]) -> Any:
    kind = _structured_kind(schema)
    if kind is not None and isinstance(value, str):
        try:
            decoded = _loads(value)
        except ValueError as exc:
            where = (
                f" (line {exc.lineno}, column {exc.colno}: {exc.msg})"
                if isinstance(exc, json.JSONDecodeError)
                else ""
            )
            problems.append(
                f"`{path}` must be a JSON {kind}, and the text sent for it is not valid JSON{where}"
            )
            return value
        if not isinstance(decoded, _KINDS[kind]):
            problems.append(f"`{path}` must be a JSON {kind}")
            return value
        value = decoded
    if isinstance(value, dict):
        props = (schema or {}).get("properties") or {}
        if props:
            value = {
                key: _walk(item, props[key], f"{path}.{key}" if path else key, problems)
                if key in props
                else item
                for key, item in value.items()
            }
    elif isinstance(value, list):
        items = (schema or {}).get("items")
        if isinstance(items, dict):
            value = [_walk(item, items, f"{path}[{i}]", problems) for i, item in enumerate(value)]
    return value


def _off_list(value: Any, schema: dict[str, Any], path: str, problems: list[str]) -> None:
    """Each value outside the closed list its field takes, with the list: a
    model that called a tool without its definition loaded can only guess it."""
    allowed = (schema or {}).get("enum")
    if allowed and value is not None and not isinstance(value, (dict, list)) and value not in allowed:
        problems.append(f"`{path}` does not take {value!r}; it takes one of: {', '.join(str(a) for a in allowed)}")
    elif isinstance(value, dict):
        props = (schema or {}).get("properties") or {}
        for key, item in value.items():
            if key in props:
                _off_list(item, props[key], f"{path}.{key}" if path else key, problems)
    elif isinstance(value, list) and isinstance((schema or {}).get("items"), dict):
        for i, item in enumerate(value):
            _off_list(item, schema["items"], f"{path}[{i}]", problems)


def read_tool_input(
    tool_input: dict[str, Any], schema: dict[str, Any], *, check_required: bool = True,
    check_unknown: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """``(input with JSON text decoded where the schema wants a list or an
    object, problems)``. A problem is a field that still cannot be read, or a
    required one left out (unless the host names those itself); with any, the
    call must not run as sent."""
    problems: list[str] = []
    value = _walk(dict(tool_input or {}), {**(schema or {}), "type": "object"}, "", problems)
    if check_required:
        for name in (schema or {}).get("required") or []:
            if value.get(name) in (None, ""):
                problems.append(f"`{name}` is required")
    if check_unknown and (schema or {}).get("additionalProperties") is False:
        # A field a closed schema does not take: shown on a card and approved,
        # the call failed after the user's yes and came back as a second card.
        props = (schema or {}).get("properties") or {}
        for name in value:
            if name not in props:
                problems.append(f"`{name}` is not a field of this tool (it takes: {', '.join(props)})")
    if check_unknown:
        # Approved with a value its tool refuses, the act fails after the
        # user's yes and comes back as another card for the same thing.
        _off_list(value, schema or {}, "", problems)
    return value, problems
