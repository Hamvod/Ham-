"""End-to-end build test using local fixtures (no network, no HF push)."""

import json
import pathlib

import pytest

import ham_data.build as build_mod
from ham_data.build import dedupe, run_build
from ham_data.sources import resolve_sources
from ham_data.validate import validate_row

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
ALL_SOURCES = ",".join(name for name, _ in resolve_sources(""))

FIXTURE_SOURCE_NAMES = [
    "xlam_function_calling_60k",
    "synth_apigen_v01",
    "toolace",
    "hermes_function_calling_v1",
    "glaive_v2",
    "when2call_sft",
    "xlam_irrelevance_75k",
    "smol_smoltalk_chat",
]


@pytest.fixture()
def fixture_loaders(monkeypatch):
    loaders = {}
    for name in FIXTURE_SOURCE_NAMES:
        fixture_path = FIXTURES / f"{name}.json"
        assert fixture_path.exists(), f"missing fixture {name}"
        rows = json.loads(fixture_path.read_text(encoding="utf-8"))
        loaders[name] = (lambda rows=rows: iter(rows))
    monkeypatch.setattr(build_mod, "LOADERS", loaders)
    return loaders


def test_full_build_from_fixtures(fixture_loaders, tmp_path):
    out = tmp_path / "processed"
    manifest = run_build(
        sources_arg=ALL_SOURCES,
        scale=1.0,
        seed=42,
        out_dir=str(out),
        repo="auto",
        strict=True,
        dry_run=True,
        min_rows=1,
    )
    train = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_rows = [json.loads(line) for line in (out / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert train and eval_rows
    assert len(train) + len(eval_rows) == manifest["totals"]["kept"]
    # every row must pass validation and follow the unified format
    for row in train + eval_rows:
        assert validate_row(row) == []
        assert row["messages"][0]["role"] == "system"
        assert row["messages"][0]["content"].startswith("You are Ham")
        assert row["id"]
    behaviors = manifest["behavior_distribution"]
    for expected in ("call", "refuse", "chat", "direct", "ask"):
        assert behaviors.get(expected, 0) >= 1, behaviors
    # preview + card + manifest written
    assert (out / "sample_preview.jsonl").exists()
    assert (out / "manifest.json").exists()
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "Ham Tool-Aware SFT Mixture" in readme
    assert "license: apache-2.0" in readme
    # IDs unique across splits
    ids = [r["id"] for r in train] + [r["id"] for r in eval_rows]
    assert len(ids) == len(set(ids))


def test_dedupe_prefers_high_priority_source():
    # same first-user content + same tool names => same dedup key
    tools = [{"name": "get_weather", "description": "d",
              "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "c"}},
                             "required": ["city"]}}]
    turns = [
        {"role": "user", "content": "What's the weather in Tokyo?"},
        {"role": "assistant", "content": "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}</tool_call>"},
    ]

    def row(source):
        return {"id": source, "source": source, "tools": tools,
                "messages": [{"role": "system", "content": "You are Ham, a helpful AI assistant."}] + turns,
                "behavior": "call", "meta": {}}

    stats_toolace = {"name": "toolace", "rows": [row("toolace")]}
    stats_hermes = {"name": "hermes_function_calling_v1", "rows": [row("hermes_function_calling_v1")]}
    totals = {"dedup_removed": 0}
    final = dedupe([stats_hermes, stats_toolace], totals)  # order should not matter
    assert totals["dedup_removed"] == 1
    assert len(final) == 1
    assert final[0]["source"] == "toolace"  # priority 0 wins over hermes (1)


def test_stratified_split_small_sources():
    rows = [{"id": str(i), "source": "xlam_function_calling_60k"} for i in range(100)]
    rows += [{"id": f"g{i}", "source": "glaive_v2"} for i in range(100)]
    eval_rows = build_mod.stratified_split(rows)
    sources = [r["source"] for r in eval_rows]
    assert sources.count("xlam_function_calling_60k") == 2
    assert sources.count("glaive_v2") == 2
