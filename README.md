# Ham

**Ham** is a small, tool-aware AI assistant built on
[HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
(Apache-2.0), with a plan to add a specific programming language after tool-awareness.

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0 | Base model: `SmolLM2-135M` | ✅ |
| 1 | **Tool-awareness dataset + SFT** (function calling, when-to-call, refusals, tool loops) | 🚧 pipeline in `pipeline/` |
| 2 | Teach a specific programming language | ⏳ |
| 3 | Combined coding assistant with tool use | ⏳ |

## Docs

- [`docs/01-tool-awareness-datasets.md`](docs/01-tool-awareness-datasets.md) — research report on tool-awareness datasets and the recommended mixture.
- [`docs/02-dataset-pipeline.md`](docs/02-dataset-pipeline.md) — runbook: build + push the dataset via GitHub Actions.

## Dataset pipeline (GitHub Actions)

The mixed tool-aware SFT dataset (~110k rows from 8 permissive-licensed sources,
converted to one unified `<tool_call>` schema) is built and pushed to the Hugging Face
Hub entirely in CI:

1. Add your Hugging Face token as the repository secret `HF_TOKEN`.
2. **Actions → Build & push Ham dataset → Run workflow** (`scale=1.0` for the full build).
3. Dataset lands at `<HF-username>/ham-tool-aware-sft-v1` with `train.jsonl`, `eval.jsonl`,
   a dataset card and a full build manifest.

CI (`.github/workflows/ci.yml`) runs the offline fixture tests on every push;
`pipeline/tests/` validates all converters, validation rules and the end-to-end build
without network access.
