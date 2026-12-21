"""Planner credit: how much better a plan does than the other plans written from the same state.

The Planner writes up to two plans per trajectory. For a question it samples G first-round plans, each is executed once, and
every first-round outcome is continued by B second-round plans (or DONE), each executed once.

1. Each round is compared within its own state. A first-round plan is compared with the other first-round plans of the
   question, by the FINAL team score averaged over its continuations: a plan that only finds out what the second round needs
   is paid for what comes of it. A second-round plan is compared with the other continuations of the same first-round outcome,
   so nothing that the first round achieved or missed enters its credit. DONE is a continuation like any other: its final
   score is the score after the first round. The credit is shared by all the tokens of the plan, the stop included.

2. Remove each Worker's luck. S_k is the team score when the Aggregator reads the report of Worker k and nothing else (the
   score without any report if the report was discarded). E_k is what the Worker's model expects S_k to be before the Worker
   starts (S_k with a hat in the paper). D_k = S_k - E_k then estimates how much better than usual the Worker did this time.
   S_k is computed with the reference answer, not predicted: a Worker cannot tell whether what it found is right. E_k has to
   be learned, and it must be subtracted, because a high S_k is partly the merit of a good subtask. The corrected scores are

       first round    Y1[i]    = mean_b S[i][b]  -  beta * ( sum_k D[i][k]  +  mean_b sum_k D[i][b][k] )
       second round   Y2[i][b] = S[i][b]         -  beta * sum_k D[i][b][k]

   with S = the frozen Aggregator's probability of the reference answer. beta is a least-squares slope fitted on past batches
   only (BetaEstimator). The subtraction leaves the expected score of a plan unchanged as long as E_k is the mean of S_k for
   every subtask; BucketCalibrator checks this per type of subtask (there is one per round), re-centres the expectations of a
   type that has drifted and shrinks beta while it does.

With the continuations weighted 1/B (credit.py), the two credits together give an unbiased gradient of the expected final
score: tests/test_planner_ca.py checks this by enumerating every outcome of a small two-round problem.

This module is plain Python (no numpy, no torch) so that the estimator can be unit-tested anywhere.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from typing import Dict, List, Sequence, Tuple


# ---- corrected score and group-relative credit ---------------------------------------------------------------
def group_relative(values: Sequence[float]) -> List[float]:
    """value_g minus the mean of the other G - 1 values."""
    n = len(values)
    if n < 2:
        return [0.0] * n
    total = sum(values)
    return [v - (total - v) / (n - 1) for v in values]


def first_round_parts(final: Sequence[Sequence[float]], stop: Sequence[float], d1: Sequence[float],
                      d2: Sequence[Sequence[float]], target: str = "final") -> Tuple[List[float], List[float]]:
    """(score, summed luck) of the first-round plans of one question; Y1 = score - beta * luck.

    final[i][b]   team score at the end of continuation b of plan i          stop[i]   team score after the first round
    d1[i]         summed luck D of the Workers of plan i                      d2[i][b]  ... of continuation b
    target="stop" is the ablation that judges a first-round plan by the score right after the first round."""
    if target == "stop":
        return list(stop), list(d1)
    return [sum(f) / len(f) for f in final], [a + sum(d) / len(d) for a, d in zip(d1, d2)]


def plan_credits(final: Sequence[Sequence[float]], stop: Sequence[float], d1: Sequence[float], d2: Sequence[Sequence[float]],
                 beta: float, target: str = "final") -> Tuple[List[float], List[List[float]]]:
    """Credits of one question: (first round [i], second round [i][b]). Arguments as in first_round_parts.

    With a single continuation there is no second plan from the same state to compare with; its credit is then the gain over
    stopping after the first round (the ablation without branching)."""
    scores, diffs = first_round_parts(final, stop, d1, d2, target)
    first = group_relative([s - beta * d for s, d in zip(scores, diffs)])
    second = []
    for f, d, s in zip(final, d2, stop):
        y = [a - beta * b for a, b in zip(f, d)]
        second.append(group_relative(y) if len(y) > 1 else [y[0] - s])
    return first, second


# ---- beta: least squares on past batches -----------------------------------------------------------------------
class BetaEstimator:
    """beta = sum(s * d) / sum(d * d) over the last `window` updates, where s and d are the score and the summed luck of a
    first-round plan (first_round_parts), both centred within their question. Both rounds use this beta. It is 0 until
    `warmup` updates have been seen and is clipped to [0, beta_max]. The current batch is added only after its credit has been
    computed, so beta never depends on the samples it is applied to.

    A poor E_k does not make beta small: S_k contains the merit of the subtask as well as the luck, and both go with the score.
    Config.subtract_luck = false sets beta to 0 by hand."""

    def __init__(self, window: int = 16, warmup: int = 8, beta_max: float = 1.0):
        self.window, self.warmup, self.beta_max = window, warmup, beta_max
        self.hist: deque = deque(maxlen=window)
        self.seen = 0

    def beta(self) -> float:
        if self.seen < self.warmup:
            return 0.0
        sd = sum(h[0] for h in self.hist)
        dd = sum(h[1] for h in self.hist)
        if dd <= 1e-12:
            return 0.0
        return min(max(sd / dd, 0.0), self.beta_max)

    def add(self, scores: Sequence[Sequence[float]], diffs: Sequence[Sequence[float]]) -> None:
        """scores[p][i], diffs[p][i]: score and summed luck of first-round plan i of question p."""
        sd = dd = 0.0
        for s_row, d_row in zip(scores, diffs):
            if len(s_row) < 2:
                continue
            s_mean, d_mean = sum(s_row) / len(s_row), sum(d_row) / len(d_row)
            for s, d in zip(s_row, d_row):
                sd += (s - s_mean) * (d - d_mean)
                dd += (d - d_mean) ** 2
        self.hist.append((sd, dd))
        self.seen += 1

    def state(self) -> Dict:
        return {"hist": list(self.hist), "seen": self.seen}

    def load_state(self, state: Dict) -> None:
        self.hist = deque([tuple(h) for h in state["hist"]], maxlen=self.window)
        self.seen = int(state["seen"])


# ---- per-type drift check of the expectations E_k --------------------------------------------------------------
class BucketCalibrator:
    """Subtask types are quantile bins of the raw expectation E_k. For every bin the mean of (S_k - calibrated E_k) over the
    last `window` updates should be 0. A batch-wide mean is not enough: one type too high and another too low cancel, and the
    Planner would still be paid for writing the type whose expectation is too high. A bin whose mean is more than z standard
    errors from 0 (with at least min_count subtasks) is re-centred by adding that mean to its offset, and beta is multiplied
    by `shrink` for the next update; beta recovers by the same factor after every update without a drifting bin.

    The check sees only what E_k tells apart. If E_k was the same for good and poor subtasks, every bin would pass and a part
    of what the Planner did well would be subtracted as luck: watch `expected_vs_alone` in the log."""

    def __init__(self, n_buckets: int = 4, window: int = 16, z: float = 3.0, min_count: int = 48,
                 shrink: float = 0.5):
        self.n_buckets, self.window, self.z, self.min_count, self.shrink = n_buckets, window, z, min_count, shrink
        self.hist: deque = deque(maxlen=window)        # per update: [(raw E_k, S_k), ...]
        self.edges: List[float] = []
        self.offsets: List[float] = [0.0] * n_buckets
        self.beta_scale = 1.0
        self.last: Dict = {}

    def bucket(self, start_raw: float) -> int:
        return bisect.bisect_right(self.edges, start_raw)

    def start(self, start_raw: float) -> float:
        """Calibrated expectation."""
        return start_raw + self.offsets[self.bucket(start_raw)]

    def add(self, pairs: Sequence[Tuple[float, float]]) -> Dict:
        """pairs: (raw expectation E_k, score of the report alone S_k) of every subtask of the batch."""
        self.hist.append([(float(a), float(b)) for a, b in pairs])
        rows = [p for update in self.hist for p in update]
        starts = sorted(a for a, _ in rows)
        n = len(starts)
        self.edges = sorted({starts[min(n - 1, (i * n) // self.n_buckets)] for i in range(1, self.n_buckets)}) \
            if n >= self.n_buckets else []
        sums = [[0, 0.0, 0.0] for _ in range(self.n_buckets)]
        for a, b in rows:
            i = self.bucket(a)
            d = b - (a + self.offsets[i])
            sums[i][0] += 1
            sums[i][1] += d
            sums[i][2] += d * d
        flagged, means = [], []
        for i, (count, total, squares) in enumerate(sums):
            mean = total / count if count else 0.0
            means.append(mean)
            if count < max(self.min_count, 2):
                continue
            var = max(squares / count - mean * mean, 0.0) * count / (count - 1)
            se = math.sqrt(var / count)
            if abs(mean) > self.z * se and abs(mean) > 1e-9:
                self.offsets[i] += mean
                flagged.append(i)
        self.beta_scale = self.beta_scale * self.shrink if flagged else min(1.0, self.beta_scale / self.shrink)
        self.last = {"edges": list(self.edges), "bucket_means": means, "flagged": flagged,
                     "offsets": list(self.offsets), "beta_scale": self.beta_scale,
                     "counts": [s[0] for s in sums]}
        return self.last

    def state(self) -> Dict:
        return {"hist": [list(u) for u in self.hist], "edges": self.edges, "offsets": self.offsets,
                "beta_scale": self.beta_scale}

    def load_state(self, state: Dict) -> None:
        self.hist = deque([[tuple(p) for p in u] for u in state["hist"]], maxlen=self.window)
        self.edges, self.offsets = list(state["edges"]), list(state["offsets"])
        self.beta_scale = float(state["beta_scale"])
