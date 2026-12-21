"""Averages for logs and credits."""
from __future__ import annotations

from typing import Dict, Sequence


def mean(values: Sequence[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def spread(values: Sequence[float]) -> Dict:
    v = sorted(values)
    return {"mean": mean(v), "p50": v[len(v) // 2], "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1]} if v else {}
