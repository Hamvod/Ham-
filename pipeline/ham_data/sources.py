"""Source registry: quotas, loaders, dedup priority.

Per-source quotas sum to ~110k at scale 1.0 (see docs/01-tool-awareness-datasets.md §5.2).
All loaders hit the Hugging Face Hub; only `xlam_function_calling_60k` is gated
(the user must accept its free terms on huggingface.co once).
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, Iterable, List, Tuple

# (source name, base quota at scale 1.0)
SOURCE_QUOTAS: List[Tuple[str, int]] = [
    ("xlam_function_calling_60k", 30000),
    ("synth_apigen_v01", 20000),
    ("toolace", 8000),
    ("hermes_function_calling_v1", 8000),
    ("glaive_v2", 8000),
    ("when2call_sft", 8000),
    ("xlam_irrelevance_75k", 3000),
    ("smol_smoltalk_chat", 25000),
]

# On duplicate (query + tool-set) keys, the first source wins.
DEDUP_PRIORITY: Dict[str, int] = {
    "toolace": 0,
    "hermes_function_calling_v1": 1,
    "synth_apigen_v01": 2,
    "xlam_function_calling_60k": 3,
    "glaive_v2": 4,
    "when2call_sft": 5,
    "xlam_irrelevance_75k": 6,
    "smol_smoltalk_chat": 7,
}

SOURCE_LICENSES = {
    "xlam_function_calling_60k": "CC-BY-4.0 (gated)",
    "synth_apigen_v01": "Apache-2.0",
    "toolace": "Apache-2.0",
    "hermes_function_calling_v1": "Apache-2.0",
    "glaive_v2": "Apache-2.0",
    "when2call_sft": "CC-BY-4.0",
    "xlam_irrelevance_75k": "see upstream card",
    "smol_smoltalk_chat": "Apache-2.0",
}

SOURCE_REPOS = {
    "xlam_function_calling_60k": "Salesforce/xlam-function-calling-60k",
    "synth_apigen_v01": "argilla/Synth-APIGen-v0.1",
    "toolace": "Team-ACE/ToolACE",
    "hermes_function_calling_v1": "NousResearch/hermes-function-calling-v1",
    "glaive_v2": "glaiveai/glaive-function-calling-v2",
    "when2call_sft": "nvidia/When2Call (train_sft)",
    "xlam_irrelevance_75k": "MadeAgents/xlam-irrelevance-7.5k",
    "smol_smoltalk_chat": "HuggingFaceTB/smol-smoltalk",
}

_HERMES_CONFIGS_PRIORITY = [
    "func_calling_singleturn",
    "func_calling_multiturn",
    "json_mode_singleturn",
    "json_mode_agentic",
    "structured_outputs_singleturn",
]

_SMOLTALK_EXCLUDED_SOURCE_KEYWORDS = ("apigen", "function", "tool")


def _load_xlam() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    return iter(ds)


def _load_synapigen() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("argilla/Synth-APIGen-v0.1", split="train")
    return iter(ds)


def _load_toolace() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("Team-ACE/ToolACE", split="train")
    return iter(ds)


def _load_hermes() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset, get_dataset_config_names
    available = set(get_dataset_config_names("NousResearch/hermes-function-calling-v1"))
    iters: List[Iterable[Dict[str, Any]]] = []
    for cfg in _HERMES_CONFIGS_PRIORITY:
        if cfg in available:
            iters.append(iter(load_dataset("NousResearch/hermes-function-calling-v1", cfg, split="train")))
    if not iters:
        raise RuntimeError("no usable hermes-function-calling-v1 configs found")
    return itertools.chain(*iters)


def _load_glaive() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    return iter(ds)


def _load_when2call() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("nvidia/When2Call", "train_sft", split="train")
    return iter(ds)


def _load_irrelevance() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("MadeAgents/xlam-irrelevance-7.5k", split="train")
    return iter(ds)


def _load_smoltalk() -> Iterable[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    excluded = tuple(_SMOLTALK_EXCLUDED_SOURCE_KEYWORDS)

    def _filtered():
        for row in ds:
            src = (row.get("source") or "").lower()
            if any(k in src for k in excluded):
                continue
            yield row

    return _filtered()


LOADERS: Dict[str, Callable[[], Iterable[Dict[str, Any]]]] = {
    "xlam_function_calling_60k": _load_xlam,
    "synth_apigen_v01": _load_synapigen,
    "toolace": _load_toolace,
    "hermes_function_calling_v1": _load_hermes,
    "glaive_v2": _load_glaive,
    "when2call_sft": _load_when2call,
    "xlam_irrelevance_75k": _load_irrelevance,
    "smol_smoltalk_chat": _load_smoltalk,
}


def resolve_sources(sources_arg: str) -> List[Tuple[str, int]]:
    """Filter SOURCE_QUOTAS by a comma-separated list of names (empty = all)."""
    if not sources_arg:
        return list(SOURCE_QUOTAS)
    wanted = [s.strip() for s in sources_arg.split(",") if s.strip()]
    unknown = [w for w in wanted if w not in dict(SOURCE_QUOTAS)]
    if unknown:
        raise SystemExit(f"Unknown source(s): {unknown}. Valid: {[n for n, _ in SOURCE_QUOTAS]}")
    return [(name, quota) for name, quota in SOURCE_QUOTAS if name in set(wanted)]
