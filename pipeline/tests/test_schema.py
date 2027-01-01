from ham_data.schema import normalize_tool, parse_tools_field


def test_normalize_openai_nested():
    raw = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City"}},
                "required": ["city"],
            },
        },
    }
    tool = normalize_tool(raw)
    assert tool["name"] == "get_weather"
    assert tool["parameters"]["required"] == ["city"]
    assert tool["parameters"]["properties"]["city"]["type"] == "string"


def test_normalize_xlam_flat():
    raw = {
        "name": "f",
        "description": "d",
        "parameters": {
            "a": {"type": "int", "description": "an int", "required": True},
            "b": {"type": "str", "description": "a str", "required": False},
        },
    }
    tool = normalize_tool(raw)
    assert tool["parameters"]["properties"]["a"]["type"] == "integer"
    assert tool["parameters"]["properties"]["b"]["type"] == "string"
    assert tool["parameters"]["required"] == ["a"]


def test_parse_tools_field_string():
    tools = parse_tools_field('[{"name": "x", "description": "d", "parameters": {}}]')
    assert len(tools) == 1 and tools[0]["name"] == "x"
    assert parse_tools_field("[]") == []
    assert parse_tools_field(None) == []
    assert parse_tools_field("not json") == []
