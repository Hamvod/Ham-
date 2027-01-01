import json
import pathlib

import pytest

from ham_data.converters import (
    convert_glaive,
    convert_hermes,
    convert_irrelevance,
    convert_smoltalk,
    convert_synapigen,
    convert_toolace,
    convert_when2call,
    convert_xlam,
)
from ham_data.parsing import parse_tool_calls_from_content

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def _rows(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def test_xlam_single_and_parallel():
    rows = [_ for _ in (convert_xlam(r) for r in _rows("xlam_function_calling_60k")) if _]
    assert len(rows) == 2
    single, parallel = rows
    assert single["behavior"] == "call"
    assert single["messages"][0]["role"] == "system"
    assert "<tools>" in single["messages"][0]["content"]
    assert single["meta"]["parallel"] is False
    calls, _ = parse_tool_calls_from_content(parallel["messages"][-1]["content"])
    assert parallel["meta"]["parallel"] is True and len(calls) == 2


def test_xlam_ignores_unknown_tool_names():
    bad = {"query": "q", "tools": '[{"name": "a", "description": "", "parameters": {}}]',
           "answers": '[{"name": "nope", "arguments": {}}]'}
    # converter allows it (schema check happens at validation), just ensure it produces a row
    row = convert_xlam(bad)
    assert row is not None


def test_synapigen_call_and_negatives():
    rows = _rows("synth_apigen_v01")
    refuse = convert_synapigen(rows[0])
    assert refuse["behavior"] == "refuse"
    assert refuse["tools"] == []
    call = convert_synapigen(rows[1])
    assert call["behavior"] == "call"
    calls, _ = parse_tool_calls_from_content(call["messages"][-1]["content"])
    assert calls[0] == {"name": "cartesian_to_polar_2D", "arguments": {"x": 3, "y": 4}}
    ask = convert_synapigen(rows[2])
    assert ask["behavior"] == "ask"


def test_toolace_extracts_tools_from_system_prompt():
    row = convert_toolace(_rows("toolace")[0])
    assert row is not None
    names = [t["name"] for t in row["tools"]]
    assert "Trending Videos" in names
    assert row["behavior"] == "call"
    assert row["meta"]["has_tool_response"] is True
    resp = row["messages"][-2]["content"]
    assert resp.startswith("<tool_response>") and resp.endswith("</tool_response>")
    parsed = json.loads(resp[len("<tool_response>"):-len("</tool_response>")])
    assert parsed[0]["name"] == "Trending Videos"


def test_hermes_native_format():
    row = convert_hermes(_rows("hermes_function_calling_v1")[0])
    assert row is not None
    assert row["behavior"] == "call"
    assert row["meta"]["has_tool_response"] is True
    assistant = [m for m in row["messages"] if m["role"] == "assistant"]
    calls, _ = parse_tool_calls_from_content(assistant[0]["content"])
    assert calls[0]["arguments"] == {"city": "Tokyo"}
    assert assistant[1]["content"].startswith("It's")


def test_glaive_call_and_refusal():
    rows = [r for r in (convert_glaive(r) for r in _rows("glaive_v2")) if r]
    assert len(rows) == 2
    call_row, refuse_row = rows
    assert call_row["behavior"] == "call"
    assert call_row["tools"][0]["name"] == "get_news_headlines"
    assistants = [m for m in call_row["messages"] if m["role"] == "assistant"]
    calls, _ = parse_tool_calls_from_content(assistants[0]["content"])
    assert calls[0]["arguments"] == {"country": "United States"}
    assert assistants[1]["content"].startswith("Here are the latest")
    resp = [m for m in call_row["messages"] if m["content"].startswith("<tool_response>")]
    assert resp and call_row["meta"]["has_tool_response"] is True
    assert refuse_row["behavior"] == "refuse"
    assert "<tool_call>" not in refuse_row["messages"][-1]["content"]


def test_when2call_tag_rewrite():
    rows = [r for r in (convert_when2call(r) for r in _rows("when2call_sft")) if r]
    assert len(rows) == 2
    assert rows[0]["behavior"] == "call"
    assert "<TOOLCALL>" not in json.dumps(rows[0]["messages"])
    calls, _ = parse_tool_calls_from_content(rows[0]["messages"][-1]["content"])
    assert calls[0]["name"] == "get_ico"
    assert rows[1]["behavior"] == "direct"


def test_irrelevance():
    row = convert_irrelevance(_rows("xlam_irrelevance_75k")[0])
    assert row["behavior"] == "refuse"
    assert "<tool_call>" not in row["messages"][-1]["content"]
    assert len(row["tools"]) == 1


def test_smoltalk_persona_prefix():
    rows = [r for r in (convert_smoltalk(r) for r in _rows("smol_smoltalk_chat")) if r]
    assert len(rows) == 2
    assert all(r["behavior"] == "chat" for r in rows)
    assert all(r["tools"] == [] for r in rows)
    sys_text = rows[1]["messages"][0]["content"]
    assert sys_text.startswith("You are Ham")
    assert "text re-writing" in sys_text
