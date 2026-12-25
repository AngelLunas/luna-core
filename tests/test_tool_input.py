

def test_a_field_a_closed_schema_does_not_take_is_named_before_any_card():
    from luna_core.engine.tool_input import read_tool_input

    schema = {"type": "object", "additionalProperties": False,
              "properties": {"title": {"type": "string"}, "due_at": {"type": "string"}}}
    _, problems = read_tool_input({"title": "Revisar", "effort": "job"}, schema, check_unknown=True)
    assert problems and "`effort` is not a field of this tool" in problems[0]
    _, none = read_tool_input({"title": "Revisar", "effort": "job"}, schema)
    assert none == []  # only the approval path asks for it


def test_a_value_off_its_closed_list_is_named_with_the_list_before_any_card():
    from luna_core.engine.tool_input import read_tool_input

    schema = {"type": "object", "additionalProperties": False, "properties": {
        "reason": {"type": "string", "enum": ["mistake", "no_longer_needed"]},
        "steps": {"type": "array", "items": {"type": "object", "properties": {"kind": {"enum": ["look", "act"]}}}}}}
    _, problems = read_tool_input({"reason": "cancelled", "steps": [{"kind": "act"}, {"kind": "wait"}]}, schema, check_unknown=True)
    assert "`reason` does not take 'cancelled'; it takes one of: mistake, no_longer_needed" in problems[0]
    assert problems[1].startswith("`steps[1].kind`") and len(problems) == 2
    _, fine = read_tool_input({"reason": "mistake"}, schema, check_unknown=True)
    _, left_out = read_tool_input({"reason": None}, schema, check_unknown=True)
    assert fine == left_out == []
