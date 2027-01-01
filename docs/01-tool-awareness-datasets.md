# Ham — Research Report: Making SmolLM2-135M Tool-Aware

**Phase 0 of the Ham project** (before programming-language training)
**Status:** research complete — dataset landscape surveyed, recommended recipe below
**Date:** 2027-01-01

---

## 1. Goal recap

| Phase | Goal | Status |
|---|---|---|
| 0 | Pick a base model | ✅ `HuggingFaceTB/SmolLM2-135M` (Apache-2.0) |
| 1 | **Make Ham tool-aware** (this report) | 📋 datasets researched |
| 2 | Teach Ham a specific programming language | ⏳ next |
| 3 | Combine: a tiny coding assistant that can call tools | ⏳ final |

"Tool-aware" means the model can do all four of these, not just one:

1. **Decision** — decide *whether* a tool is needed (call vs. answer directly vs. ask a clarifying question vs. say "no tool can do this").
2. **Selection** — pick the *right* tool from a list of schemas (including distractors).
3. **Formatting** — emit a *valid, schema-conforming* call: correct name, correct JSON arguments, correct types, then stop and wait for the result.
4. **Loop handling** — read a tool *result* and continue the conversation (multi-turn, chained/parallel calls).

---

## 2. Baseline model facts (SmolLM2-135M)

- 135M params, transformer decoder, **Apache-2.0**, pretrained on ~2T tokens (FineWeb-Edu, DCLM, The Stack).
- Context window **8192 tokens** — long enough for tool schemas + multi-turn loops, but keep training sequences ≈2048–4096 for speed.
- English-centric; ChatML-style chat template (`<|im_start|>…<|im_end|>`).
- The official Instruct sibling (SmolLM2-135M-Instruct) was SFT'd on **`HuggingFaceTB/smol-smoltalk`** (~485k samples), which *includes an APIGen function-calling subset* — proof that 135M-scale models can absorb tool-calling SFT.
- At this size, **full-parameter SFT is cheap** (the model is ~270 MB in bf16). LoRA/QLoRA is optional, not required. Full FT is actually preferable: no adapter-merge step, and small models benefit from updating all weights.

**Practical consequence for data:** a 135M model can learn *one* tool-call format well, not many. Everything must be converted to a **single unified schema** before training (recommendation in §5).

---

## 3. Dataset catalog

### Tier 1 — Core tool-calling SFT (positives: query → tool call)

| Dataset | Size | Format | License | Access | What it teaches |
|---|---|---|---|---|---|
| [`argilla/Synth-APIGen-v0.1`](https://huggingface.co/datasets/argilla/Synth-APIGen-v0.1) | 49.4k | OpenAI-style `tools` + `query` + `answers` | Apache-2.0 | open | Python-function calls **plus built-in negatives** ("no tools provided", "lacks parameters"). The exact FC data family SmolLM2 used. |
| [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | 60k | `query`/`tools`/`answers` JSON | CC-BY-4.0 | **gated** (accept terms) | 3,673 real executable APIs, 21 categories; verified by format-check + execution + semantics (>95% human-verified); ~50% parallel calls. Trained xLAM-1b-fc-r (BFCL 78.9%). |
| [`Team-ACE/ToolACE`](https://huggingface.co/datasets/Team-ACE/ToolACE) | 11.3k | ShareGPT-style `system`+`conversations` | Apache-2.0 | open | 26,507 APIs across 390 domains; nested params, parallel + dependent calls, some refusals; includes simulated tool responses. |
| [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | 11.6k (5 subsets) | Hermes `<tool_call>` JSON format | Apache-2.0 | open | Multi-turn, tool-responses + follow-ups, JSON mode, structured extraction. The **Hermes format is the de-facto standard** (vLLM `--tool-call-parser hermes`). |
| [`glaiveai/glaive-function-calling-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | 113k | raw `SYSTEM/USER/ASSISTANT` strings | Apache-2.0 | open | Human-written multi-turn; strong "when NOT to call" refusals; ~74% no-call rows. **Older format (`<functioncall>`), needs re-parsing; weak transfer alone.** |
| [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | ~485k (incl. `apigen` subset) | chat `messages` | Apache-2.0 | open | The exact SFT mix of SmolLM2-135M-Instruct — keeps general chat ability intact while adding tool data. |

### Tier 2 — Decision & negative data (the "awareness" part)

| Dataset | Size | License | What it teaches |
|---|---|---|---|
| [`nvidia/When2Call`](https://huggingface.co/datasets/nvidia/When2Call) | 15k SFT + 9k DPO + 3.9k test | CC-BY-4.0 | Exactly the decision skill: call / ask-for-info / decline / answer-directly. Built from BFCL + xLAM. **Caveat:** the SFT split is ~50% decline + ~49% ask + ~1% direct — it's a *corrective* set, must be mixed with positive call data, and its `<TOOLCALL>` tags must be rewritten to your chosen format. |
| [`MadeAgents/xlam-irrelevance-7.5k`](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) | 7.5k | (see card) | Ground-truth tool *removed* from the tool list → model must refuse. Directly attacks tool hallucination. Used to train Hammer2.1. |
| [`Salesforce/APIGen-MT-5k`](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | 5k multi-turn | **CC-BY-NC-4.0** ⚠️ | Verified τ-bench style agent trajectories (retail/airline). Skip if Ham must stay commercially usable — the CC-BY-NC + GPT-4 clause conflicts with commercial use. |

### Tier 3 — Larger / agentic sources (optional, heavy)

| Dataset | Size | License | Note |
|---|---|---|---|
| `nvidia/Nemotron-SFT-Agentic-v2` | ~992k | NVIDIA Open Model License | Huge multi-turn agentic SFT; overkill for 135M but good for sampling a slice. |
| `ToolMind` (Nov 2025) | ~369k | research release | Reasoning-enhanced tool use, 20k+ tools. Heavy sequences — long for 8k context. |
| `MadeAgents/HammerBench` | ~61k | see card | Multi-turn FC benchmark-style data from the Hammer project. |
| `BitAgent/tool_calling` | ~551k | see card | Large synthetic FC corpus; quality varies. |
| `driaforall/pythonic-function-calling` | ~82k | open | Python-style tool calling (calls as code). Interesting *bridge* dataset: tool calls + Python in one format. |

### Datasets to avoid (for this project)

- `Salesforce/APIGen-MT-5k` — CC-BY-NC + OpenAI-competition clause.
- Any dataset that ships **many different call formats** without conversion (Glaive raw, ToolACE raw) — fine as *sources*, never train raw.

---

## 4. What the evidence says about small models

Key findings from recent work that directly shape the Ham recipe:

1. **Tiny models can learn tool calling.** xLAM-1b-fc-r (1B) hit 78.9% on BFCL; FunctionGemma (270M, Gemma-3-based, Dec 2025) was released specifically for edge function calling; community Qwen2.5-0.5B fine-tunes went from ~4% → ~79% exact-match on BFCL-simple after tool SFT. 135M is below all of these, so expectations should be: *reliable on a fixed, small tool set* (the Ham tools), not open-domain agent competence.

2. **LoRA worked best in one systematic Qwen3 study (0.6B–32B), but the bigger finding is about data mixture:** Glaive-trained models transferred *worse* than zero-shot to xLAM (64.8% vs 73.7%) because Glaive is narrow and single-call; a **uniform mixture of xLAM + ToolACE + Glaive** was the strongest overall choice. → For Ham: mix sources, don't single-source, and re-format everything.

3. **Restraint data must be mixed in deliberately.** One documented fine-tune found that training on When2Call's SFT split alone made tool-calling *worse* (because it contains almost no positive calls) — mixing ~1/3 positive xLAM calls + ~2/3 When2Call ask/decline rows restored all three behaviors. → Ham's mix keeps positives dominant with a corrective slice.

4. **Distractors and function masking build robustness.** Hammer (0.5B–7B) showed that renaming tools/params to opaque ids during training and injecting look-alike distractor tools forces the model to *read schemas* instead of memorizing names. Cheap to implement during data prep.

5. **Format consistency is everything at this scale.** The When2Call data wraps calls in `<TOOLCALL>`; Qwen uses `<tool_call>`; Glaive uses `<functioncall>`. One documented case: training on the raw tags taught the model the *wrong* tag and the eval then mis-scored every correct call. → Pick ONE format for Ham and rewrite every sample into it.

---

## 5. Recommended recipe for Ham-135M (Phase 1)

### 5.1 Unified target format

Use the **Hermes convention** inside SmolLM2's ChatML template (most widely supported downstream):

```
<|im_start|>system
You are Ham, a helpful assistant with access to the following tools:
<tools> [{ "name": ..., "description": ..., "parameters": {...} }, ...] </tools>
When you need a tool, reply with exactly one block:
<tool_call> {"name": "...", "arguments": {...}} </tool_call>
Otherwise answer normally in plain text.<|im_end|>
<|im_start|>user
...question...<|im_end|>
<|im_start|>assistant
<tool_call> {"name": "...", "arguments": {...}} </tool_call><|im_end|>
<|im_start|>user
<tool_response> {...result...} </tool_response><|im_end|>
<|im_start|>assistant
...final answer...<|im_end|>
```

Multi-call turns = two `<tool_call>` blocks in one assistant turn.

### 5.2 Mixture (~110k samples, deduped, all converted to the format above)

| Source | Rows | Role |
|---|---|---|
| `xlam-function-calling-60k` (gated — accept terms on HF, free) | 30k | main positives, parallel calls |
| `argilla/Synth-APIGen-v0.1` | 20k | positives + built-in negatives; same family SmolLM2 used |
| `Team-ACE/ToolACE` | 8k | diverse APIs, nested args, dependent calls |
| `NousResearch/hermes-function-calling-v1` | 8k | multi-turn loops + JSON mode |
| `glaiveai/glaive-function-calling-v2` (re-parsed) | 8k | conversational no-call / refusal style |
| `nvidia/When2Call` `train_sft` (tags rewritten) | 8k | decision training: ask / decline / direct |
| `MadeAgents/xlam-irrelevance-7.5k` | 3k | hard negatives (hallucination guard) |
| `HuggingFaceTB/smol-smoltalk` (short-sample subset) | 25k | keeps general chat + instruction ability |

Augmentations at prep time (cheap, high value): inject 1–4 look-alike **distractor tools** into ~40% of samples; shuffle tool order; occasionally rename tools to force schema reading (Hammer-style function masking, applied to a *copy* of the data, not all of it).

### 5.3 Training sketch (TRL)

- `SFTTrainer`, **full fine-tune** (no LoRA needed at 135M), bf16.
- LR ≈ **3e-4 → 1e-3** range with cosine + warmup ~5% (start 3e-4; tiny models tolerate higher), 2–3 epochs, seq len 4096 (most tool samples are short).
- **Assistant-only loss masking** — loss on assistant turns only, never on system/user/tool_response.
- Effective batch ~64 (e.g. bs 16 × grad-accum 4 on a single mid-range GPU). At ~110k × 3 epochs this is roughly a few GPU-hours — runnable on Colab-class hardware.
- Split off 2% as eval; watch for format collapse (invalid JSON rate).

### 5.4 Evaluation

| Benchmark | Measures | Source |
|---|---|---|
| **BFCL** (Berkeley Function-Calling Leaderboard) | AST match, parallel, irrelevance | `gorilla-llm/Berkeley-Function-Calling-Leaderboard` |
| **When2Call** MCQ test | call vs ask vs decline vs direct | `nvidia/When2Call` `test` split (3.6k MCQ + eval code) |
| Held-out xLAM / ToolACE slices | exact-match on unseen APIs | keep 1–2k rows out of training |

Simpler in-house checks also work at this scale: valid-JSON rate, tool-selection accuracy with distractors, refusal accuracy on irrelevant queries.

---

## 6. Risks & constraints

1. **Licensing:** all recommended datasets are permissive (Apache-2.0 / CC-BY-4.0) **except** APIGen-MT-5k (CC-BY-NC) which is excluded. xLAM-60k is CC-BY-4.0 but **gated** — the user must log into HuggingFace and accept its terms once (free); HF token needed in the download environment.
2. **English-only data** — fine for a coding assistant, but Ham will stay English-centric like its base model.
3. **Ceiling at 135M:** expect solid behavior on a curated tool set (dozens of tools, clear schemas) and weaker open-ended agentic behavior. If Phase 1 results disappoint, the fallback is `SmolLM2-360M` (same family, same recipe, ~2.7× compute) — the dataset plan doesn't change.
4. **Don't train on raw mixed formats** — every conversion error becomes a trained-in habit at this size. Validate the converted corpus with a schema checker before training.

---

## 7. Preview of Phase 2 (programming language)

The same infrastructure gets reused: unified chat format + assistant-only masking. Planned data directions (to be researched properly when Phase 1 is done):

- **Which language?** (user decision — Python, JavaScript, Amharic-language docs, etc. — affects dataset choice)
- Smol-family options: `self-oss-instruct` subset inside `smol-smoltalk` (already in the mix above), `Self-Oss-Starcoder2-Instruct`.
- The Stack / StarCoder2-style per-language pretraining slices for continued pretraining, then code-SFT.
- Ideal sequencing: Phase 1 SFT → Phase 2 code continued-pretraining (small) → code-SFT (mix ~10% tool data back in so Phase 1 isn't forgotten).

---

## 8. Sources

- SmolLM2 model card — https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- smoltalk / smol-smoltalk cards — https://huggingface.co/datasets/HuggingFaceTB/smoltalk , https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
- xLAM / APIGen — https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k , https://arxiv.org/abs/2406.18518
- Synth-APIGen — https://huggingface.co/datasets/argilla/Synth-APIGen-v0.1
- ToolACE — https://huggingface.co/datasets/Team-ACE/ToolACE , https://arxiv.org/html/2409.00920
- Hermes FC v1 — https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1
- Glaive v2 — https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2
- When2Call — https://huggingface.co/datasets/nvidia/When2Call , https://github.com/NVIDIA/When2Call
- xlam-irrelevance-7.5k / Hammer function masking — https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k , https://github.com/MadeAgents/Hammer
- APIGen-MT-5k — https://huggingface.co/datasets/Salesforce/APIGen-MT-5k
- Dataset-mixture transfer study (Qwen3 0.6B–32B, SFT vs GRPO vs LoRA) — https://aclanthology.org/2026.realm-1.90.pdf
- Small-model FC fine-tune logs (0.5B/1.5B/3B) — https://huggingface.co/siva-0104/qwen2.5-0.5b-toolcall-abstain-v6
- Edge function-calling survey (FunctionGemma 270M) — https://monday8am.com/blog/2025/12/10/function-calling-edge-ai.html
- Curated post-training dataset list — https://github.com/mlabonne/llm-datasets
- TRL tool-calling fine-tuning guides — https://huggingface.co/docs/microsoft-azure/en/machine-learning/examples/tool-calling-agent-fine-tuning , https://falcon-lm.github.io/tutorials/tool-calling-finetuning-guide/
- When2Call SFT/DPO mixing case study — https://huggingface.co/blog/Kebire/fine-tuning-is-an-art
