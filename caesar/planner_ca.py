"""Planner credit: how much more this decomposition scores, on average, than the other decompositions of the
same question. The Planner writes G plans per question and each is executed once.

1. Remove each Worker's luck. For Worker k of a plan, D_k = (reading after hand-off) - (start reading) estimates
   how much more than usual it contributed this time. The corrected score of the plan is

       Y = S - beta * sum_k D_k                      S = Aggregator's probability of the reference answer

   beta is a least-squares slope fitted on past batches only (BetaEstimator). The subtraction leaves the expected
   score of a plan unchanged as long as the start reading of every type of subtask equals the mean of its
   hand-off readings; BucketCalibrator checks this per type, re-centres the start readings of a type that has
   drifted and shrinks beta while it does.

2. Remove the luck of how reports happen to combine. A Worker sees only the question and its own subtask, so a
   (subtask, report) block is a valid execution of the same line in a sibling plan. Blocks at the same position are
   swapped between the G plans of a question; the Aggregator re-reads every new combination (forward passes only,
   no search is re-run) and the corrected score is recomputed with the reading differences of that combination.

3. In every combination a plan's credit is its corrected score minus the mean corrected score of the other G - 1
   plans, shared by all tokens of the plan including the stop. Combinations are weighted by the joint probability
   that the Planner writes that whole group of plans under its actual sampling distribution (stop included).
   SwapChain does this with a Metropolis walk over single swaps: the observed combination is an exact draw from
   that distribution, so the walk needs no burn-in and its average is unbiased for any number of steps.
   This needs the observed combination to consist of exactly the token sequences whose probabilities are compared.
   A plan that was sampled in any other form than the canonical rendering + end token (extra text, another
   tokenisation, cut at the length limit) is therefore `frozen`: it is never swapped and keeps its own tokens.
   Swaps map canonical plans to canonical plans, so which plans are frozen does not change along the walk.

The credit is attached to the RECOMBINED plan (its coefficient multiplies grad log pi of the recombined plan);
averaging the scores back onto the original plan would be biased.

This module is plain Python (no numpy, no torch) so that the estimator can be unit-tested anywhere.
"""
from __future__ import annotations

import bisect
import itertools
import math
import random
from collections import defaultdict, deque
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REAL, STOP, NULL = "R", "S", "N"
LOGP_FLOOR = -1e9

Block = Tuple[int, int]            # (index of the plan the block was executed in, line position)
Content = Tuple[Block, ...]        # the blocks of one recombined plan, in line order
BatchFn = Callable[[List[Tuple[int, Content]]], List[float]]


# ---- corrected score and group-relative credit ---------------------------------------------------------------
def planner_diff(start_reading: float, handoff_value: float) -> float:
    """Reading difference of one Worker as it enters the Planner's score: what the Worker turned out to be worth
    once it had handed in, minus what it was expected to be worth before it started. `handoff_value` is the
    reading after the hand-off for a report that reached the Aggregator, and 0 for a report that was discarded by
    the evidence check: a discarded report contributes nothing to the team score, and that is known exactly."""
    return handoff_value - start_reading


def corrected_score(score: float, diffs: Sequence[float], beta: float) -> float:
    return score - beta * sum(diffs)


def group_relative(values: Sequence[float]) -> List[float]:
    """value_g minus the mean of the other G - 1 values."""
    n = len(values)
    if n < 2:
        return [0.0] * n
    total = sum(values)
    return [v - (total - v) / (n - 1) for v in values]


# ---- beta: least squares on past batches -----------------------------------------------------------------------
class BetaEstimator:
    """beta = sum(s * d) / sum(d * d) over the last `window` updates, where s and d are the team score and the
    summed reading difference of a plan, both centred within their question. It is 0 until `warmup` updates have
    been seen and is clipped to [0, beta_max]. The current batch is added only after its credit has been computed,
    so beta never depends on the samples it is applied to."""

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
        """scores[p][g], diffs[p][g]: team score and summed reading difference of plan g of question p."""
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


# ---- per-type drift check of the start readings ----------------------------------------------------------------
class BucketCalibrator:
    """Subtask types are quantile bins of the raw start reading. For every bin the mean of
    (hand-off reading - calibrated start reading) over the last `window` updates should be 0. A batch-wide mean is
    not enough: one type too high and another too low cancel, and the Planner would still be paid for writing the
    type whose start reading is too high. A bin whose mean is more than z standard errors from 0 (with at least
    min_count subtasks) is re-centred by adding that mean to its offset, and beta is multiplied by `shrink` for
    the next update; beta recovers by the same factor after every update without a drifting bin."""

    def __init__(self, n_buckets: int = 4, window: int = 16, z: float = 3.0, min_count: int = 48,
                 shrink: float = 0.5):
        self.n_buckets, self.window, self.z, self.min_count, self.shrink = n_buckets, window, z, min_count, shrink
        self.hist: deque = deque(maxlen=window)        # per update: [(raw start reading, hand-off value), ...]
        self.edges: List[float] = []
        self.offsets: List[float] = [0.0] * n_buckets
        self.beta_scale = 1.0
        self.last: Dict = {}

    def bucket(self, start_raw: float) -> int:
        return bisect.bisect_right(self.edges, start_raw)

    def start(self, start_raw: float) -> float:
        """Calibrated start reading."""
        return start_raw + self.offsets[self.bucket(start_raw)]

    def add(self, pairs: Sequence[Tuple[float, float]]) -> Dict:
        """pairs: (raw start reading, hand-off value on the Planner's side) of every subtask of the batch."""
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


# ---- sibling swaps -------------------------------------------------------------------------------------------------
def slot_kinds(n_lines: int, max_lines: int) -> List[str]:
    """A plan as max_lines slots: its lines, then the stop (when there is room for one), then nothing. Treating the
    stop as a slot keeps plans of different lengths in one scheme: a swap is allowed only if both results are
    again lines, stop, nothing."""
    kinds = [REAL] * min(n_lines, max_lines)
    if n_lines < max_lines:
        kinds.append(STOP)
        kinds += [NULL] * (max_lines - n_lines - 1)
    return kinds


def well_formed(kinds: Sequence[str]) -> bool:
    stopped = False
    for kind in kinds:
        if stopped:
            if kind != NULL:
                return False
        elif kind == NULL:
            return False
        elif kind == STOP:
            stopped = True
    return True


class SwapChain:
    """The combination state of one question: assign[k][g] is the plan whose slot k is currently used by plan g."""

    def __init__(self, n_lines: Sequence[int], max_lines: int, seed: int = 0,
                 frozen: Sequence[int] = ()):
        self.G, self.K = len(n_lines), max_lines
        self.kinds = [slot_kinds(n, max_lines) for n in n_lines]
        self.assign = [list(range(self.G)) for _ in range(self.K)]
        self.frozen = frozenset(frozen)
        self.rng = random.Random(seed)

    def key(self, g: int) -> Tuple[int, ...]:
        return tuple(self.assign[k][g] for k in range(self.K))

    def kinds_of(self, key: Sequence[int]) -> List[str]:
        return [self.kinds[src][k] for k, src in enumerate(key)]

    def content(self, key: Sequence[int]) -> Content:
        return tuple((src, k) for k, src in enumerate(key) if self.kinds[src][k] == REAL)

    def contents(self) -> List[Content]:
        return [self.content(self.key(g)) for g in range(self.G)]

    def propose(self) -> Optional[Tuple[int, int, int, Content, Content]]:
        """Pick a slot and two plans uniformly (a symmetric proposal). Returns (k, g, h, new content of g, new
        content of h), or None when the swap changes nothing, touches a frozen plan or does not give two well-formed
        plans."""
        k = self.rng.randrange(self.K)
        g = self.rng.randrange(self.G)
        h = self.rng.randrange(self.G - 1)
        if h >= g:
            h += 1
        if g in self.frozen or h in self.frozen:
            return None
        key_g, key_h = list(self.key(g)), list(self.key(h))
        kind_g, kind_h = self.kinds[key_g[k]][k], self.kinds[key_h[k]][k]
        if kind_g == kind_h and kind_g != REAL:
            return None
        key_g[k], key_h[k] = key_h[k], key_g[k]
        if not (well_formed(self.kinds_of(key_g)) and well_formed(self.kinds_of(key_h))):
            return None
        return k, g, h, self.content(key_g), self.content(key_h)

    def apply(self, k: int, g: int, h: int) -> None:
        self.assign[k][g], self.assign[k][h] = self.assign[k][h], self.assign[k][g]


def _fill(cache: List[Dict], fn: BatchFn, wanted: List[Tuple[int, Content]], floor: Optional[float] = None) -> None:
    todo = list(dict.fromkeys((c, ct) for c, ct in wanted if ct not in cache[c]))
    if not todo:
        return
    values = fn(todo)
    assert len(values) == len(todo)
    for (c, ct), v in zip(todo, values):
        v = float(v)
        if floor is not None and not v > floor:   # also catches -inf and nan
            v = floor
        cache[c][ct] = v


def run_chains(chains: Sequence[SwapChain], n_steps: int, logp_fn: BatchFn, y_fn: BatchFn,
               use_weights: bool = True) -> Tuple[List[Dict[Content, float]], Dict]:
    """Walk every question's combination for n_steps swap proposals and average the group-relative credit.

    logp_fn(items) and y_fn(items) receive (question index, content) pairs and return one number each: the log
    probability that the Planner writes that plan (under its sampling distribution, stop included) and the
    corrected score of that plan. Calls are batched over questions and cached, so a model forward pass is spent
    only on plans that were not seen before.

    Returns (coefs, stats). coefs[c][content] is the coefficient of grad log pi(plan) for question c: the average
    over the n_steps + 1 visited states of credit / G. With n_steps = 0 this is plain group-relative credit.
    """
    P = len(chains)
    logp_cache: List[Dict] = [dict() for _ in chains]
    y_cache: List[Dict] = [dict() for _ in chains]
    current = [ch.contents() for ch in chains]
    blocked = 0         # executed plans whose recomputed probability is 0 (bf16 rounding at the top-k edge)
    if use_weights and n_steps > 0:
        start = [(c, ct) for c in range(P) for g, ct in enumerate(current[c]) if g not in chains[c].frozen]
        _fill(logp_cache, logp_fn, start, LOGP_FLOOR)
        blocked = sum(logp_cache[c][ct] <= LOGP_FLOOR for c, ct in start)
    _fill(y_cache, y_fn, [(c, ct) for c in range(P) for ct in current[c]])
    coefs: List[Dict[Content, float]] = [defaultdict(float) for _ in chains]
    valid, accepted = [0] * P, [0] * P
    visited = [{tuple(sorted(current[c]))} for c in range(P)]

    def accumulate(c: int) -> None:
        credit = group_relative([y_cache[c][ct] for ct in current[c]])
        for ct, a in zip(current[c], credit):
            coefs[c][ct] += a / chains[c].G

    for c in range(P):
        accumulate(c)
    for _ in range(n_steps):
        proposals = [ch.propose() if ch.G >= 2 else None for ch in chains]
        if use_weights:
            _fill(logp_cache, logp_fn, [(c, ct) for c, p in enumerate(proposals) if p for ct in (p[3], p[4])],
                  LOGP_FLOOR)
        moved = []
        for c, p in enumerate(proposals):
            if p is None:
                continue
            valid[c] += 1
            k, g, h, new_g, new_h = p
            ok = True
            if use_weights:
                old_lp = (logp_cache[c][current[c][g]], logp_cache[c][current[c][h]])
                new_lp = (logp_cache[c][new_g], logp_cache[c][new_h])
                u = chains[c].rng.random()
                if min(old_lp + new_lp) <= LOGP_FLOOR:
                    # a plan of probability zero under the sampling distribution: no valid ratio, keep the pairing
                    ok = False
                else:
                    d = sum(new_lp) - sum(old_lp)
                    ok = d >= 0 or u < math.exp(d)
            if ok:
                chains[c].apply(k, g, h)
                current[c][g], current[c][h] = new_g, new_h
                accepted[c] += 1
                moved.append(c)
                visited[c].add(tuple(sorted(current[c])))
        _fill(y_cache, y_fn, [(c, ct) for c in moved for ct in current[c]])
        for c in range(P):
            accumulate(c)
    out = [{ct: v / (n_steps + 1) for ct, v in coef.items()} for coef in coefs]
    stats = {"valid_rate": sum(valid) / max(1, n_steps * P), "accept_rate": sum(accepted) / max(1, sum(valid)),
             "distinct_states": sum(len(v) for v in visited) / max(1, P),
             "plans_scored": sum(len(c) for c in y_cache) / max(1, P),
             "frozen": sum(len(ch.frozen) for ch in chains), "observed_zero_prob": blocked}
    return out, stats


# ---- exact reference (small groups; used by the tests) -------------------------------------------------------------
def enumerate_states(n_lines: Sequence[int], max_lines: int) -> List[List[Content]]:
    """Every slot-wise reassignment whose G plans are all well formed; the identity comes first."""
    G = len(n_lines)
    chain = SwapChain(n_lines, max_lines)
    states = []
    for perms in itertools.product(itertools.permutations(range(G)), repeat=max_lines):
        keys = [tuple(perms[k][g] for k in range(max_lines)) for g in range(G)]
        if all(well_formed(chain.kinds_of(key)) for key in keys):
            states.append([chain.content(key) for key in keys])
    return states


def exact_coefs(states: Sequence[Sequence[Content]], logp: Callable[[Content], float],
                y: Callable[[Content], float], use_weights: bool = True) -> Dict[Content, float]:
    """Posterior-weighted credit coefficients over all states (the quantity run_chains estimates)."""
    logw = [sum(logp(ct) for ct in state) if use_weights else 0.0 for state in states]
    top = max(logw)
    w = [math.exp(v - top) for v in logw]
    z = sum(w)
    coef: Dict[Content, float] = defaultdict(float)
    for state, weight in zip(states, w):
        credit = group_relative([y(ct) for ct in state])
        for ct, a in zip(state, credit):
            coef[ct] += weight / z * a / len(state)
    return dict(coef)
