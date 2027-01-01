from ham_data.converters import convert_xlam
from ham_data.validate import validate_row


def _row(answers='[{"name": "f", "arguments": {"a": "x"}}]'):
    return convert_xlam({
        "query": "do the thing",
        "tools": '[{"name": "f", "description": "d", "parameters": {"a": {"type": "string", "description": "a", "required": true}}}]',
        "answers": answers,
    })


def test_valid_row_passes():
    row = _row()
    assert row is not None
    assert validate_row(row) == []


def test_unknown_tool_name_fails():
    row = _row('[{"name": "not_f", "arguments": {"a": "x"}}]')
    errors = validate_row(row)
    assert any("unknown tool" in e for e in errors)


def test_missing_required_arg_fails():
    row = _row('[{"name": "f", "arguments": {}}]')
    assert any("missing required arg" in e for e in validate_row(row))


def test_wrong_type_fails():
    row = _row('[{"name": "f", "arguments": {"a": 123}}]')
    assert any("declared string" in e for e in validate_row(row))


def test_missing_user_turn_fails():
    row = _row()
    row["messages"] = [m for m in row["messages"] if m["role"] != "user"]
    assert any("no user turn" in e for e in validate_row(row))
