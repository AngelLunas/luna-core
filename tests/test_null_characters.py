"""A null character in what a model writes: Postgres refuses it, and the turn was lost."""
import json
from types import SimpleNamespace

from luna_core.core.db import engine
from luna_core.core.nul import json_for_db, without_nul
from luna_core.llm.providers.generic import _responses_output_to_blocks

NUL = chr(0)


def test_it_leaves_every_string_and_nothing_else_changes():
    said = {"a" + NUL: ["x" + NUL + "y", 3, None, {"b": True}], "c": "limpio"}
    assert without_nul(said) == {"a": ["xy", 3, None, {"b": True}], "c": "limpio"}


def test_what_is_saved_as_json_has_none():
    assert engine.dialect._json_serializer is json_for_db
    assert json.loads(json_for_db({"t": "se" + NUL + "ca"})) == {"t": "seca"}
    # the escape typed as text is text
    typed = {"t": "\\u0000", "x": "día"}
    assert json.loads(json_for_db(typed)) == typed


def test_a_tool_call_runs_without_it():
    call = SimpleNamespace(type="function_call", call_id="c1", id="i1", name="write", arguments=json.dumps({"why": "hu" + NUL + "mus"}))
    blocks, _ = _responses_output_to_blocks(SimpleNamespace(output=[call]))
    assert blocks[0]["input"] == {"why": "humus"}
