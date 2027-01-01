"""Dataset card (README.md) and manifest generation for the Ham mixture."""

from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Dict, List

FORMAT_VERSION = "ham-tool-sft-v1"

SOURCE_LICENSES = {
    "xlam_function_calling_60k": "CC-BY-4.0 (gated; accept terms on the HF dataset page)",
    "synth_apigen_v01": "Apache-2.0",
    "toolace": "Apache-2.0",
    "hermes_function_calling_v1": "Apache-2.0",
    "glaive_v2": "Apache-2.0",
    "when2call_sft": "CC-BY-4.0",
    "xlam_irrelevance_75k": "see upstream card",
    "smol_smoltalk_chat": "Apache-2.0",
}

SOURCE_UPSTREAM = {
    "xlam_function_calling_60k": "Salesforce/xlam-function-calling-60k",
    "synth_apigen_v01": "argilla/Synth-APIGen-v0.1",
    "toolace": "Team-ACE/ToolACE",
    "hermes_function_calling_v1": "NousResearch/hermes-function-calling-v1",
    "glaive_v2": "glaiveai/glaive-function-calling-v2",
    "when2call_sft": "nvidia/When2Call (train_sft)",
    "xlam_irrelevance_75k": "MadeAgents/xlam-irrelevance-7.5k",
    "smol_smoltalk_chat": "HuggingFaceTB/smol-smoltalk",
}


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def make_readme(manifest: Dict[str, Any]) -> str:
    total = manifest["totals"]["kept"]
    per_source_rows = "\n".join(
        f"| `{s['name']}` | {SOURCE_UPSTREAM.get(s['name'], '—')} | "
        f"{SOURCE_LICENSES.get(s['name'], '—')} | {_fmt_int(s['kept'])} | "
        f"{', '.join(f'{k}: {v}' for k, v in sorted(s.get('behaviors', {}).items())) or '—'} |"
        for s in manifest["sources"] if s.get("status") == "ok"
    )
    failed_rows = "\n".join(
        f"| `{s['name']}` | {s['status']} |" for s in manifest["sources"] if s.get("status") != "ok"
    )
    behavior_rows = "\n".join(
        f"| {k} | {_fmt_int(v)} | {v / total * 100:.1f}% |"
        for k, v in sorted(manifest.get("behavior_distribution", {}).items(), key=lambda kv: -kv[1])
    )
    example = manifest.get("example_row")
    example_block = (
        "```json\n" + json.dumps(example, ensure_ascii=False, indent=2)[:2000] + "\n```"
        if example else "_n/a_"
    )
    failed_block = (
        "\n### Failed / skipped sources\n\n| Source | Status |\n|---|---|\n" + failed_rows + "\n"
        if failed_rows else ""
    )
    generated = manifest.get("generated_at", "")
    scale = manifest.get("scale", 1.0)
    return f"""---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- function-calling
- tool-use
- agents
- smollm2
- ham
- sft
- synthetic
size_categories:
- 10K<n<100K
pretty_name: Ham Tool-Aware SFT Mixture v1
---

# Ham Tool-Aware SFT Mixture (v1)

Supervised-fine-tuning mixture that teaches **Ham** (fine-tuned from
[HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)) to be a
**tool-aware assistant**: deciding when to call a tool, selecting the right tool from
schemas (including distractors), emitting valid `<tool_call>` JSON, and continuing the
conversation from `<tool_response>` results.

Part of the Ham project — see the research report in the repo:
`docs/01-tool-awareness-datasets.md`.

- **Generated:** {generated} (build scale {scale})
- **Rows:** {_fmt_int(total)} total — train {_fmt_int(manifest['totals']['train'])} / eval {_fmt_int(manifest['totals']['eval'])}
- **Format:** `{FORMAT_VERSION}` (JSONL, one conversation per line, ChatML-ready content)
- **Language:** English

## Composition

| Source | Upstream | License | Rows | Behaviors |
|---|---|---|---|---|
{per_source_rows}
{failed_block}
## Behavior distribution

| Behavior | Rows | % |
|---|---|---|
{behavior_rows}

Behaviors: `call` = emits one or more `<tool_call>` blocks; `refuse` = no tool fits / none available;
`ask` = required parameters missing; `direct` = answers in plain text with tools present; `chat` = general instruction data (no tools).

## Unified format

Every sample is converted to **one** schema (Hermes convention inside plain ChatML content):

- System prompt: Ham persona + `<tools>[{{"name", "description", "parameters"}}...]</tools>` + tool-use rules.
- Assistant tool calls: `<tool_call>{{"name": "...", "arguments": {{...}}}}</tool_call>` (multiple blocks = parallel calls).
- Tool results: user turn containing `<tool_response>{{...}}</tool_response>`.
- `tools` field carries the canonical flat tool schemas for the row.

Loss masking for training: compute loss on assistant turns only.

### Example

{example_block}

## Load

```python
from datasets import load_dataset
ds = load_dataset("{'REPO_ID'}", data_files={{"train": "train.jsonl", "eval": "eval.jsonl"}})
```

## Source licenses & citation

- `Salesforce/xlam-function-calling-60k` — CC-BY-4.0, cite APIGen (Liu et al., 2024).
- `argilla/Synth-APIGen-v0.1` — Apache-2.0.
- `Team-ACE/ToolACE` — Apache-2.0, cite ToolACE (Liu et al., 2024).
- `NousResearch/hermes-function-calling-v1` — Apache-2.0.
- `glaiveai/glaive-function-calling-v2` — Apache-2.0.
- `nvidia/When2Call` (train_sft) — CC-BY-4.0.
- `MadeAgents/xlam-irrelevance-7.5k` — see upstream card.
- `HuggingFaceTB/smol-smoltalk` — Apache-2.0.

## Limitations

- English only; tool data is synthetic (positive rows are schema/execution-verified by their pipelines).
- Built for a 135M-param model: expect reliability on a curated tool set, not open-ended agency.
- Known gap inherited from public data: limited multi-turn repair after failed calls.
"""


def make_manifest(stats: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        **stats,
    }
