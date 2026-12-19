"""Worker credit: one number per step, computed from a single trajectory.

A Worker that takes T steps (tool calls, then the report) has T + 1 readings

    V[0], ..., V[T-1]   read before each step (V[0] is the start reading, before any search)
    V[T]                read after the report has been handed in

Each reading predicts the report's contribution C to the team: the drop of the Aggregator's probability of the
reference answer when the report is removed (one extra Aggregator forward pass, no generation). The credit of step
t is the generalised advantage estimate over the reading changes,

    delta[t] = gamma * V[t+1] - V[t]                                    t = 0 .. T-1
    A[t]     = sum_{l >= t} (gamma * lam)^(l-t) * delta[l]  +  (gamma * lam)^(T-t) * w * (C - V[T])

After the hand-off the contribution can still move, because of the other Workers and of the Aggregator, but not
because of anything this Worker did; hence the small weight w on the last term. A Worker that searched well is then
not punished when a teammate fails. A fabricated quote is the Worker's own doing, so that case uses w = 1 with
c_min in place of C (the report itself is discarded, so its actual contribution is 0). With lam = 1 and w = 1 the
credit is the Monte Carlo form C - V[t].

The readings are trained on the same quantities (the SAPO recipe): V[T] is regressed on C, and V[t] on the
lambda-return built from the later readings and C.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple


def step_advantages(readings: Sequence[float], contribution: float, lam: float = 0.95, gamma: float = 1.0,
                    terminal_weight: float = 0.2) -> List[float]:
    """A[0..T-1] for readings V[0..T] (len T + 1)."""
    T = len(readings) - 1
    if T < 1:
        return []
    acc = terminal_weight * (contribution - readings[T])
    out = [0.0] * T
    for t in range(T - 1, -1, -1):
        delta = gamma * readings[t + 1] - readings[t]
        acc = delta + gamma * lam * acc
        out[t] = acc
    return out


def reading_targets(readings: Sequence[float], contribution: float, lam: float = 0.95,
                    gamma: float = 1.0) -> List[float]:
    """Regression targets for V[0..T]: lambda-returns with the full terminal term; the last target is C itself."""
    T = len(readings) - 1
    adv = step_advantages(readings, contribution, lam, gamma, terminal_weight=1.0)
    return [readings[t] + adv[t] for t in range(T)] + [contribution]


def worker_credit(readings: Sequence[float], contribution: float, fabricated: bool, lam: float, gamma: float,
                  terminal_weight: float, c_min: float = -1.0) -> Tuple[List[float], List[float]]:
    """(step advantages, reading targets). `contribution` is the report's actual contribution to the team score
    (0 for a report that was discarded). A Worker whose report has a fabricated quote is credited as if its
    contribution were c_min, at full weight; the readings are still regressed on the actual contribution, so the
    penalty never leaks into the readings or into the Planner's score."""
    targets = reading_targets(readings, contribution, lam, gamma)
    if fabricated:
        return step_advantages(readings, c_min, lam, gamma, terminal_weight=1.0), targets
    return step_advantages(readings, contribution, lam, gamma, terminal_weight), targets


def annealed(update: int, warmup: int, target: float) -> float:
    """Linear schedule from 1 to `target` over the first `warmup` updates. While the readings are untrained the
    credit is the Monte Carlo form (lam = w = 1), which is unbiased for any reading."""
    if warmup <= 0 or update >= warmup:
        return target
    return 1.0 + (target - 1.0) * (update / float(warmup))


def std_scale(values: Sequence[float], eps: float = 1e-8) -> float:
    """Standard deviation of the values; credits are divided by one batch-wide scale, never per group. A batch
    without spread (all credits equal) is left unscaled instead of being blown up."""
    n = len(values)
    if n < 2:
        return 1.0
    mean = sum(values) / n
    std = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
    return std if std > eps else 1.0
