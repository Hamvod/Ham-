# Ham — Dataset Pipeline Runbook (Phase 1: tool-awareness)

The pipeline in [`pipeline/`](../pipeline/) builds the mixed tool-aware SFT dataset
described in [`01-tool-awareness-datasets.md`](01-tool-awareness-datasets.md) §5.2 and
pushes it to the Hugging Face Hub. Everything runs in **GitHub Actions** using the
`HF_TOKEN` repository secret — nothing touches your local machine.

## One-time setup

1. **HF token as a repo secret**: GitHub → `Hamvod/Ham-` → Settings → Secrets and
   variables → Actions → `HF_TOKEN` (a Hugging Face token with **write** scope).
2. **Accept the gated dataset** (free, one click): log in on huggingface.co and open
   <https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k> → accept the
   terms. Without this, that source (30k rows, the main positives) is skipped.

## Run it

Go to **Actions → Build & push Ham dataset → Run workflow**:

| Input | Meaning |
|---|---|
| `scale` | `1.0` = full ~110k mixture. Use `0.05` for a quick smoke build. |
| `sources` | Leave empty for all 8 sources, or a comma list (see names below). |
| `hf_repo` | `auto` = creates `<your-HF-username>/ham-tool-aware-sft-v1`. Or a custom repo id. |
| `strict` | `true` = fail if any source can't be loaded (e.g. gated xLAM not accepted). |

The workflow: installs deps → runs offline tests → checks `HF_TOKEN` → downloads and
converts all sources → validates → dedupes → stratified 98/2 train/eval split →
writes `train.jsonl`, `eval.jsonl`, `README.md` (dataset card), `manifest.json` →
creates the HF dataset repo and uploads.

CLI equivalent (runs anywhere with `HF_TOKEN` set):

```bash
cd pipeline
pip install -r requirements.txt
python -m ham_data.build --scale 1.0 --repo auto --out data/processed
```

## Source names (for the `sources` input)

`xlam_function_calling_60k`, `synth_apigen_v01`, `toolace`,
`hermes_function_calling_v1`, `glaive_v2`, `when2call_sft`,
`xlam_irrelevance_75k`, `smol_smoltalk_chat`

## Output format (unified, `ham-tool-sft-v1`)

One JSON object per line:

```json
{
  "id": "…",
  "source": "xlam_function_calling_60k",
  "messages": [
    {"role": "system", "content": "You are Ham, … <tools>[…]</tools> …"},
    {"role": "user", "content": "…"},
    {"role": "assistant", "content": "<tool_call>{\"name\": …, \"arguments\": {…}}</tool_call>"},
    {"role": "user", "content": "<tool_response>{…}</tool_response>"},
    {"role": "assistant", "content": "…final answer…"}
  ],
  "tools": [{"name": "…", "description": "…", "parameters": {"type": "object", "properties": {…}, "required": [……]}}],
  "behavior": "call | refuse | ask | direct | chat",
  "meta": {"n_tool_calls": 1, "parallel": false, "has_tool_response": false}
}
```

Training notes: plain ChatML content (SmolLM2's template renders it as-is, no tool-token
support needed); compute loss on assistant turns only; all 8 sources are converted to
this single schema — never train on raw mixed formats.

## Guarantees

- Every row passes `validate.py` checks: parseable `<tool_call>` JSON, tool names exist
  in the row's schema, required args present, arg types match, balanced
  `<tool_response>` blocks, no chat-template token leakage.
- Deterministic: fixed seeds; the manifest records git sha, scale, per-source
  kept/dropped counts, behavior distribution.
- Cross-source dedup on (normalized first user query + tool names), priority-ordered.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `xlam_function_calling_60k: failed: GatedRepoError` | Accept the dataset terms on HF, re-run. |
| `Secret HF_TOKEN is not set` | Add the `HF_TOKEN` secret to the GitHub repo. |
| Push 403 on HF | Token needs **write** access (fine-grained: enable repo write). |
| Build drops many rows in one source | Check `manifest.json` → `invalid_examples` in the workflow artifacts. |
