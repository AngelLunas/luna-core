"""What the user reads carries no provider citation mark, and a call that
failed beside words already read is fixed without writing them again; a gated
call missing a field is told it is missing, not that it cannot be read."""
from __future__ import annotations

from luna_core.engine.agent import _ALREADY_READ, _after_words, _refusal_of
from luna_core.llm.providers.generic import _CiteFilter, _uncited

MARK = "citeturn2search0"


def test_a_citation_mark_is_dropped_from_the_text():
    assert _uncited(f"Usa 18/6 en vegetativo.{MARK} Luego 12/12.") == "Usa 18/6 en vegetativo. Luego 12/12."


def test_a_mark_split_across_deltas_is_held_until_it_closes():
    f = _CiteFilter()
    out = f.feed("Usa 18/6.ci") + f.feed("teturn2") + f.feed("search0 Luego 12/12.")
    assert out == "Usa 18/6. Luego 12/12."


def test_a_failed_call_beside_words_is_sent_back_with_no_new_words():
    ok = {"type": "tool_result", "tool_use_id": "a", "content": "hecho"}
    bad = {"type": "tool_result", "tool_use_id": "b", "content": "falta `title`", "is_error": True}
    out = _after_words([ok, bad])
    assert out[0] == ok
    assert out[1]["content"].endswith(_ALREADY_READ)
    assert _after_words(out)[1]["content"].count(_ALREADY_READ) == 1


def test_a_missing_field_is_said_missing_and_bad_json_is_said_unreadable():
    assert "Add what is missing" in _refusal_of(["`title` is required"])
    assert "as real JSON" in _refusal_of(["`items` is not valid JSON (line 1, column 3)"])


def test_a_refused_value_is_fixed_not_resent_as_json():
    out = _refusal_of(["risks[0] no se puede guardar: String should have at most 40 characters"])
    assert "real JSON" not in out and "Fix each of those values" in out
