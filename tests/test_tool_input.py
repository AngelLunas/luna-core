

def test_a_field_a_closed_schema_does_not_take_is_named_before_any_card():
    from luna_core.engine.tool_input import read_tool_input

    schema = {"type": "object", "additionalProperties": False,
              "properties": {"title": {"type": "string"}, "due_at": {"type": "string"}}}
    _, problems = read_tool_input({"title": "Revisar", "effort": "job"}, schema, check_unknown=True)
    assert problems and "`effort` is not a field of this tool" in problems[0]
    _, none = read_tool_input({"title": "Revisar", "effort": "job"}, schema)
    assert none == []  # only the approval path asks for it
