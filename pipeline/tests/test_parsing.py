import json

from ham_data.parsing import (
    extract_json_objects,
    extract_tool_defs,
    parse_ace_calls,
    parse_kwargs,
    parse_tool_calls_from_content,
)


def test_extract_json_objects_concatenated():
    text = '{"name": "a", "parameters": {"x": 1}}\n{"name": "b"}'
    objs = list(extract_json_objects(text))
    assert len(objs) == 2
    assert objs[0]["name"] == "a"
    assert objs[1]["name"] == "b"


def test_extract_tool_defs_from_prose():
    text = 'You are an expert. Functions: [{"name": "Trending Videos", "parameters": {"type": "object", "properties": {}}}] end.'
    defs = extract_tool_defs(text)
    assert len(defs) == 1
    assert defs[0]["name"] == "Trending Videos"


def test_parse_tool_calls_nested_arguments():
    content = 'before <tool_call>{"name": "f", "arguments": {"opts": {"a": [1, 2]}, "s": "x}"}}</tool_call> after'
    calls, text = parse_tool_calls_from_content(content)
    assert len(calls) == 1
    assert calls[0]["arguments"]["s"] == "x}"
    assert calls[0]["arguments"]["opts"]["a"] == [1, 2]
    assert text == "before  after"


def test_parse_kwargs_quotes_and_commas():
    args = parse_kwargs('trend_type="MARKET_INDEXES", country="us", n=3, flag=true, list=[1, "a,b"]')
    assert args["trend_type"] == "MARKET_INDEXES"
    assert args["country"] == "us"
    assert args["n"] == 3
    assert args["flag"] is True
    assert args["list"] == [1, "a,b"]


def test_parse_kwargs_single_quotes():
    args = parse_kwargs("country='United States', code=42")
    assert args["country"] == "United States"
    assert args["code"] == 42


def test_parse_ace_calls():
    text = '[Market Trends API(trend_type="MARKET_INDEXES", country="us")][GetCompetitions()]'
    calls = parse_ace_calls(text)
    assert [c["name"] for c in calls] == ["Market Trends API", "GetCompetitions"]
    assert calls[0]["arguments"]["country"] == "us"


def test_glaive_arguments_as_string():
    from ham_data.parsing import parse_glaive_call
    call = parse_glaive_call('{"name": "get_news_headlines", "arguments": \'{"country": "United States"}\'}')
    assert call == {"name": "get_news_headlines", "arguments": {"country": "United States"}}
    call2 = parse_glaive_call('{"name": "f2", "arguments": {"x": 1, "y": "s"}}')
    assert call2["arguments"] == {"x": 1, "y": "s"}
    call3 = parse_glaive_call('{"name": "f3", "arguments": \'{ "a": "with \' quote"}\'}')
    assert call3["name"] == "f3"
