"""Deterministic sampling helpers (reservoir sampling keeps memory at O(quota))."""

from __future__ import annotations

import random
from typing import Any, Iterable, List


def reservoir_take(iterable: Iterable[Any], n: int, seed: int = 42) -> List[Any]:
    """Uniform, seeded sample of n items from an arbitrary (possibly streaming) iterable."""
    rng = random.Random(seed)
    out: List[Any] = []
    seen = 0
    for item in iterable:
        seen += 1
        if len(out) < n:
            out.append(item)
        else:
            j = rng.randint(0, seen - 1)
            if j < n:
                out[j] = item
    return out
