"""Planner credit: how much better a plan does than what else could have been done from the same state.

The Planner writes in rounds. In every round it is shown what came of the previous ones and writes another plan, or DONE. A
question gets G root trajectories. On its way a root may be split in two: before the Planner writes a round, a coin decides
whether this decision is sampled twice, and both halves then go on independently (team.run_team).

1. The return. A trajectory that ends after round K has the return  gamma^(K-1) * S_K,  with S_t = the frozen Aggregator's
   probability of the reference answer from the reports of rounds 1..t. Every further round costs the share 1 - gamma of the
   score, so it is worth sending out only if it is expected to raise the score by more than that. A fixed price per round would
   be larger than any gain where scores are a few hundredths, and nobody would be sent out.

2. Remove each Worker's luck. S_k is the team score when the Aggregator reads the report of Worker k and nothing else (the
   score without any report if the report was discarded). E_k is what the Worker's model expects S_k to be before the Worker
   starts (S_k with a hat in the paper). S_k - E_k then estimates how much better than usual the Worker did this time; D_t is
   the sum over the Workers of round t. S_k is computed with the reference answer, not predicted: a Worker cannot tell whether
   what it found is right. E_k has to be learned, and it must be subtracted, because a high S_k is partly the merit of a good
   subtask. The value of stopping after round t is

       W_t = gamma^(t-1) * S_t  -  beta * sum_{u <= t} gamma^(u-1) * D_u

   and W_K is the corrected return. The luck of a round is discounted by the number of that round, not by the last one: when
   the Planner stops depends on how lucky the Workers were, so gamma^(K-1) * D_u does not average out, gamma^(u-1) * D_u does.
   beta is a least-squares slope fitted on past batches only (BetaEstimator). The subtraction leaves the expected return of a
   plan unchanged as long as E_k is the mean of S_k for every subtask; BucketCalibrator checks this per type of subtask,
   re-centres the expectations of a type that has drifted and shrinks beta while it does.

3. Compare within one state. The credit of the plan of round t is W_K (its mean over both halves when the split came later)
   minus

       round 1            the mean W_K of the other roots of the question: a plan that only finds out what later rounds need
                          is paid for what comes of it
       the split round    W_K of the other half, which went on from the same state
       any other round    W_{t-1}, the value of stopping instead. DONE then has credit 0, and a plan is credited with what it
                          and the rounds after it add

   Each of these depends on the state but not on the plan, so nothing that earlier rounds achieved or missed enters the credit.
   The credit is shared by all the tokens of the reply, the stop included.

A split trajectory counts half for each half (credit.py). The credits together then give an unbiased gradient of the expected
return: tests/test_planner_ca.py checks this by enumerating every outcome of a small problem with three rounds. The coin must be
thrown before the decision: choosing the split among the decisions a finished trajectory has gone through would favour short
ones, and the reference would depend on the plan after all.

This module is plain Python (no numpy, no torch) so that the estimator can be unit-tested anywhere.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# ---- return, value of stopping, credit -------------------------------------------------------------------------
def group_relative(values: Sequence[float]) -> List[float]:
    """value_g minus the mean of the other G - 1 values."""
    n = len(values)
    if n < 2:
        return [0.0] * n
    total = sum(values)
    return [v - (total - v) / (n - 1) for v in values]


@dataclass
class Path:
    """One trajectory. scores[t], luck[t]: the team score after round t and the summed luck of the Workers of round t;
    decisions: how often the Planner wrote, one more than there are rounds when it wrote DONE."""
    scores: List[float]
    luck: List[float]
    decisions: int

    def discounted(self, gamma: float) -> Tuple[float, float]:
        """(return, luck) at the end; the corrected return is return - beta * luck."""
        return gamma ** (len(self.scores) - 1) * self.scores[-1], sum(gamma ** t * d for t, d in enumerate(self.luck))

    def values(self, beta: float, gamma: float) -> List[float]:
        """W: the value of stopping after round t."""
        out, luck = [], 0.0
        for t, (s, d) in enumerate(zip(self.scores, self.luck)):
            luck += gamma ** t * d
            out.append(gamma ** t * s - beta * luck)
        return out


@dataclass
class Root:
    """One root trajectory: its path, or two paths that agree in all rounds before `split`, the decision taken twice."""
    paths: List[Path]
    split: Optional[int] = None


@dataclass
class Credit:
    path: int           # 0 or 1; decisions before the split are listed for path 0 only
    decision: int       # 0: the plan of round 1
    value: float
    weight: float       # the share of the root trajectory that this decision stands for


def first_round_parts(root: Root, gamma: float, target: str = "final") -> Tuple[float, float]:
    """(return, luck) that the plan of round 1 is judged by. target="stop" is the ablation that judges it by the score right
    after round 1."""
    if target == "stop":
        return root.paths[0].scores[0], root.paths[0].luck[0]
    parts = [p.discounted(gamma) for p in root.paths]
    return sum(r for r, _ in parts) / len(parts), sum(d for _, d in parts) / len(parts)


def plan_credits(roots: Sequence[Root], beta: float, gamma: float, target: str = "final") -> List[List[Credit]]:
    """The credit of every reply of the Planner to one question, root by root."""
    parts = [first_round_parts(root, gamma, target) for root in roots]
    first = group_relative([r - beta * d for r, d in parts])
    out = []
    for root, a in zip(roots, first):
        values = [p.values(beta, gamma) for p in root.paths]
        share = 1.0 / len(values)
        mean_end = sum(v[-1] for v in values) * share
        credits = [Credit(0, 0, a, 1.0)]
        for i, (path, v) in enumerate(zip(root.paths, values)):
            for t in range(1, path.decisions):
                if root.split is None or t > root.split:
                    credits.append(Credit(i, t, v[-1] - v[t - 1], share))
                elif t == root.split:
                    credits.append(Credit(i, t, v[-1] - values[1 - i][-1], share))
                elif i == 0:
                    credits.append(Credit(0, t, mean_end - v[t - 1], 1.0))
        out.append(credits)
    return out


# ---- beta: least squares on past batches -----------------------------------------------------------------------
class BetaEstimator:
    """beta = sum(s * d) / sum(d * d) over the last `window` updates, where s and d are the return and the luck of a
    first-round plan (first_round_parts), both centred within their question. All rounds use this beta. It is 0 until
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
        """scores[p][i], diffs[p][i]: return and luck of first-round plan i of question p."""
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
