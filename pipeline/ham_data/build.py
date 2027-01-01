"""Ham tool-aware SFT mixture builder.

Pipeline: download (HF Hub) -> convert -> validate -> dedupe -> mix -> split -> write JSONL
-> generate dataset card + manifest -> push to the Hugging Face Hub.

CLI:
    python -m ham_data.build [--scale 1.0] [--sources a,b] [--repo auto]
                             [--out data/processed] [--strict] [--dry-run]
                             [--seed 42]

The HF token is read from the HF_TOKEN / HF_HUB_TOKEN environment variable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

from .card import make_manifest, make_readme
from .converters import CONVERTERS
from .prompt import row_chars
from .sampling import reservoir_take
from .sources import DEDUP_PRIORITY, LOADERS, SOURCE_REPOS, resolve_sources
from .validate import validate_row

MAX_CHARS = 28000  # ~7.4k tokens, safely inside SmolLM2's 8192 context
EVAL_FRACTION = 0.02

_LEAK_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>")


def _git_sha() -> str:
    for env in ("GITHUB_SHA",):
        if os.environ.get(env):
            return os.environ[env]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=10).strip()
    except Exception:
        return "unknown"


def _row_key(row: Dict[str, Any]) -> str:
    first_user = next(
        (m["content"] for m in row["messages"] if m["role"] == "user" and not m["content"].startswith("<tool_response>")),
        "",
    )
    norm = re.sub(r"\s+", " ", first_user).strip().lower()
    names = ",".join(sorted(t["name"] for t in row["tools"]))
    return hashlib.sha256(f"{norm}|{names}".encode("utf-8")).hexdigest()


def _row_id(row: Dict[str, Any]) -> str:
    payload = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(f"{row['source']}|{payload}".encode("utf-8")).hexdigest()[:16]


def collect_source(name: str, quota: int, seed: int) -> Dict[str, Any]:
    """Load one source, convert, validate, sample `quota` valid rows (reservoir)."""
    convert = CONVERTERS[name]
    stats = {
        "name": name,
        "upstream": SOURCE_REPOS.get(name, ""),
        "requested": quota,
        "seen": 0,
        "converted": 0,
        "kept": 0,
        "dropped_convert": 0,
        "dropped_invalid": 0,
        "dropped_long": 0,
        "dropped_leak": 0,
        "status": "ok",
        "error": None,
        "invalid_examples": [],
        "behaviors": {},
        "rows": [],
    }
    try:
        stream = LOADERS[name]()
    except Exception as exc:  # noqa: BLE001 - report any loader failure
        stats["status"] = f"failed: {type(exc).__name__}"
        stats["error"] = str(exc)[:500]
        return stats

    def _converted():
        for raw in stream:
            stats["seen"] += 1
            row = convert(raw)
            if row is None:
                stats["dropped_convert"] += 1
                continue
            stats["converted"] += 1
            yield row

    # Reservoir-sample `quota` candidates first so a huge source cannot explode memory.
    candidates = reservoir_take(_converted(), quota * 2, seed=seed)
    for row in candidates:
        if stats["kept"] >= quota:
            break
        errors = validate_row(row)
        if errors:
            stats["dropped_invalid"] += 1
            if len(stats["invalid_examples"]) < 5:
                stats["invalid_examples"].append(errors[:3])
            continue
        if row_chars(row) > MAX_CHARS:
            stats["dropped_long"] += 1
            continue
        joined = " ".join(m["content"] for m in row["messages"])
        if _LEAK_RE.search(joined):
            stats["dropped_leak"] += 1
            continue
        row["id"] = _row_id(row)
        row["meta"]["behavior"] = row["behavior"]
        stats["rows"].append(row)
        stats["kept"] += 1
        stats["behaviors"][row["behavior"]] = stats["behaviors"].get(row["behavior"], 0) + 1
    if stats["status"] == "ok" and stats["kept"] == 0:
        stats["status"] = "failed: 0 rows kept"
    return stats


def dedupe(source_stats: List[Dict[str, Any]], stats: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cross-source dedup; earlier DEDUP_PRIORITY wins. Mutates per-source `kept` counts."""
    seen: set = set()
    final: List[Dict[str, Any]] = []
    ordered = sorted(
        [s for s in source_stats if s["rows"]],
        key=lambda s: DEDUP_PRIORITY.get(s["name"], 99),
    )
    for stat in ordered:
        kept_rows = []
        for row in stat["rows"]:
            key = _row_key(row)
            if key in seen:
                stats["dedup_removed"] += 1
                continue
            seen.add(key)
            kept_rows.append(row)
        stat["kept"] = len(kept_rows)
        stat["rows"] = kept_rows
        final.extend(kept_rows)
    return final


def stratified_split(rows: List[Dict[str, Any]], eval_fraction: float = EVAL_FRACTION) -> List[Dict[str, Any]]:
    """Return the eval rows (deterministic: first ceil(fraction) rows per source from a seeded shuffle)."""
    import random

    rng = random.Random(1234)
    by_source: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    eval_rows: List[Dict[str, Any]] = []
    for source_rows in by_source.values():
        shuffled = source_rows[:]
        rng.shuffle(shuffled)
        take = max(1, round(len(shuffled) * eval_fraction)) if len(shuffled) >= 50 else min(1, len(shuffled))
        eval_rows.extend(shuffled[:take])
    return eval_rows


def run_build(sources_arg: str = "", scale: float = 1.0, seed: int = 42, out_dir: str = "data/processed",
              repo: str = "auto", strict: bool = False, dry_run: bool = False,
              token: Optional[str] = None, private: bool = False, min_rows: int = 1000) -> Dict[str, Any]:
    quotas = resolve_sources(sources_arg)
    print(f"[ham-data] building mixture: scale={scale}, sources={[n for n, _ in quotas]}, out={out_dir}")

    source_stats = []
    for name, quota in quotas:
        scaled = max(1, round(quota * scale))
        print(f"[ham-data] source {name}: quota={scaled}")
        stat = collect_source(name, scaled, seed=seed + DEDUP_PRIORITY.get(name, 0))
        print(
            f"[ham-data]   seen={stat['seen']} converted={stat['converted']} kept={stat['kept']} "
            f"dropped(conv={stat['dropped_convert']}, invalid={stat['dropped_invalid']}, "
            f"long={stat['dropped_long']}, leak={stat['dropped_leak']})"
        )
        if stat["status"] != "ok":
            print(f"[ham-data]   !! {name}: {stat['status']}: {stat['error']}")
            if strict:
                raise SystemExit(f"Strict mode: source '{name}' failed: {stat['status']}: {stat['error']}")
        source_stats.append(stat)

    totals = {
        "dedup_removed": 0,
        "invalid_removed": sum(s["dropped_invalid"] for s in source_stats),
        "convert_removed": sum(s["dropped_convert"] for s in source_stats),
    }
    rows = dedupe(source_stats, totals)
    if len(rows) < min_rows:
        raise SystemExit(
            f"Only {len(rows)} usable rows collected (minimum is {min_rows}). "
            "Likely causes: gated dataset not accepted (Salesforce/xlam-function-calling-60k), "
            "missing HF_TOKEN, or network failure. Re-run with --strict to see the full error."
        )

    import random
    rng = random.Random(seed)
    rng.shuffle(rows)
    eval_rows_set = {r["id"] for r in stratified_split(rows)}
    eval_rows = [r for r in rows if r["id"] in eval_rows_set]
    train_rows = [r for r in rows if r["id"] not in eval_rows_set]

    os.makedirs(out_dir, exist_ok=True)
    def _write(path: str, data: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for row in data:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write(os.path.join(out_dir, "train.jsonl"), train_rows)
    _write(os.path.join(out_dir, "eval.jsonl"), eval_rows)
    with open(os.path.join(out_dir, "sample_preview.jsonl"), "w", encoding="utf-8") as fh:
        for row in train_rows[:20]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    behavior_dist = Counter(r["behavior"] for r in rows)
    example = next((r for r in rows if r["behavior"] == "call" and r["meta"].get("has_tool_response")), None) \
        or next((r for r in rows if r["behavior"] == "call"), None)
    public_stats = []
    for s in source_stats:
        public_stats.append({k: v for k, v in s.items() if k != "rows"})
    manifest = make_manifest({
        "git_sha": _git_sha(),
        "seed": seed,
        "scale": scale,
        "sources": public_stats,
        "totals": {
            "kept": len(rows),
            "train": len(train_rows),
            "eval": len(eval_rows),
            "dedup_removed": totals["dedup_removed"],
            "invalid_removed": totals["invalid_removed"],
            "convert_removed": totals["convert_removed"],
        },
        "behavior_distribution": dict(behavior_dist),
        "target_repo": repo,
        "example_row": example,
    })
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    readme = make_readme(manifest).replace("{'REPO_ID'}", _card_repo_placeholder(repo, token, dry_run))
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme)

    print(f"[ham-data] wrote {len(train_rows)} train / {len(eval_rows)} eval rows to {out_dir}")
    print(f"[ham-data] behaviors: {dict(behavior_dist)}")

    if dry_run:
        print("[ham-data] dry run: skipping HF push")
        return manifest
    from .push import get_token, push, resolve_repo_id
    tok = get_token(token)
    repo_id = resolve_repo_id(repo, tok)
    url = push(out_dir, repo_id, tok, private=private)
    print(f"[ham-data] pushed to {url}")
    return manifest


def _card_repo_placeholder(repo: str, token: Optional[str], dry_run: bool) -> str:
    if dry_run:
        return "USERNAME/ham-tool-aware-sft-v1"
    from .push import get_token, resolve_repo_id
    try:
        return resolve_repo_id(repo, get_token(token))
    except SystemExit:
        return "USERNAME/ham-tool-aware-sft-v1"


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Ham tool-aware SFT mixture.")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for quotas (1.0 = ~110k rows)")
    parser.add_argument("--sources", type=str, default="", help="Comma-separated subset of sources (empty = all)")
    parser.add_argument("--repo", type=str, default="auto", help="HF dataset repo id ('auto' = <whoami>/ham-tool-aware-sft-v1)")
    parser.add_argument("--out", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict", action="store_true", help="Fail if any source fails to load")
    parser.add_argument("--dry-run", action="store_true", help="Build locally without pushing to the Hub")
    parser.add_argument("--private", action="store_true", help="Create the HF dataset repo as private")
    args = parser.parse_args(argv)
    run_build(
        sources_arg=args.sources,
        scale=args.scale,
        seed=args.seed,
        out_dir=args.out,
        repo=args.repo,
        strict=args.strict,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
