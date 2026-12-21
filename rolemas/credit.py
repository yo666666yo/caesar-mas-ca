"""From executed trajectories to training samples: the glue between the team, the models and the two credit modules.

Everything a credit needs beyond the trajectories themselves is a forward pass: `aggregator.logprob` (the frozen Aggregator's
probability of the reference answer, given any set of reports) and `worker.read` (the readings of the Workers' model). Nothing
is generated, no search is re-run and no judge model is called.

    groups[p][i]   the continuations of first-round plan i of question p (team.run_team): trajectories that share rounds[0]
    assign_credit  -> Samples (sequences.py): one for every reply of the Planner; for every Worker one with its whole
                      conversation, which holds the advantage of each step and the target of the readings before each
                      step, and a short one for the reading after the hand-off

Weights. A first round is sampled once and continued B times, so a trajectory holds one first round and one of the B
continuations. Second-round samples therefore count 1/B each, for both roles: a batch then weighs the two rounds as single
trajectories would, and the Planner's two credits add up to the gradient of the expected final score (planner_ca.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Sequence, Tuple

from . import evidence as E
from . import planner_ca as PC
from . import prompts as PR
from . import team as T
from . import worker_ca as WC
from .stats import mean, spread
from .sequences import Read, Sample

Groups = List[List[List[T.Rollout]]]


@dataclass
class Line:
    """One executed line of a plan. A first-round line is listed once, however many continuations share it."""
    block: T.Block
    question: str
    plans: List[List[str]]           # the plans up to and including its own: what the reading may see
    k: int                           # its position in its plan
    trajectories: List[T.Rollout]    # the trajectories it is part of
    weight: float                    # see "Weights" above

    @property
    def round(self) -> int:
        return len(self.plans) - 1


class CreditState:
    """What the Planner credit remembers between updates: the history behind beta and the drift checks, one per round (the
    second-round Planner chooses between sending Workers out and DONE, so a bias shared by all the Workers of that round
    matters and must not be hidden by the first round)."""

    def __init__(self, cfg):
        self.beta = PC.BetaEstimator(cfg.beta_window, cfg.beta_warmup, cfg.beta_max)
        self.calib = [PC.BucketCalibrator(cfg.n_buckets, cfg.beta_window, cfg.drift_z, cfg.drift_min_count, cfg.beta_shrink)
                      for _ in range(cfg.rounds)]

    def beta_scale(self) -> float:
        return min(c.beta_scale for c in self.calib)

    def state(self) -> Dict:
        return {"beta": self.beta.state(), "calib": [c.state() for c in self.calib]}

    def load_state(self, state: Dict) -> None:
        self.beta.load_state(state["beta"])
        for c, saved in zip(self.calib, state["calib"]):
            c.load_state(saved)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 1e-18 or syy <= 1e-18:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


# ---- team score ------------------------------------------------------------------------------------------------------
def score_key(r: T.Rollout, rounds: Optional[int] = None, without: Collection[Tuple[int, int]] = ()) -> Tuple:
    return r.question, r.gold, tuple(r.reports(rounds, without))


class Scorer:
    """Team score S = the frozen Aggregator's probability of the reference answer given a set of reports (teacher forced: one
    forward pass, no generation). Cached by the exact set of reports."""

    def __init__(self, aggregator):
        self.aggregator = aggregator
        self.cache: Dict[Tuple, float] = {}
        self.calls = 0

    def scores(self, keys: Sequence[Tuple]) -> List[float]:
        todo = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if todo:
            prompts = [self.aggregator.chat(PR.aggregator_messages(q, list(reports))) for q, _, reports in todo]
            completions = [PR.answer_completion(gold) for _, gold, _ in todo]
            self.calls += len(todo)
            for k, lp in zip(todo, self.aggregator.logprob(prompts, completions)):
                self.cache[k] = math.exp(min(float(lp), 0.0)) if lp == lp else 0.0
        return [self.cache[k] for k in keys]


def left_out(r: T.Rollout, ln: Line, remove_dependents: bool) -> List[Tuple[int, int]]:
    """The (round, line) pairs that go when the report of `ln` is removed from trajectory r: the report itself and, for a
    first-round report, the second-round lines that say they continue it. Their reports already contain what it found, so
    removing it alone would hide most of what it was worth."""
    gone = [(ln.round, ln.k)]
    if remove_dependents and ln.round == 0 and len(r.rounds) > 1:
        gone += [(1, j) for j, used in enumerate(r.rounds[1].uses) if ln.k in used]
    return gone


def executed_lines(groups: Groups) -> List[Line]:
    out = []
    for family in (f for group in groups for f in group):
        first = family[0].rounds[0]
        out += [Line(b, family[0].question, [first.lines], k, family, 1.0) for k, b in enumerate(first.blocks)]
        for r in family:
            for rd in r.rounds[1:]:
                out += [Line(b, r.question, [first.lines, rd.lines], k, [r], 1.0 / len(family))
                        for k, b in enumerate(rd.blocks)]
    return out


def alone_key(ln: Line) -> Tuple:
    """The report of `ln` as the only one the Aggregator reads, or no report at all if it was discarded. It is always shown as
    line 1 of round 1, so that the score depends on nothing but the question, the subtask and the report."""
    b = ln.block
    r = ln.trajectories[0]
    return r.question, r.gold, ((0, 0, b.subtask, b.report),) if b.visible else ()


def advantages(credits: Sequence[float], weights: Sequence[float]) -> Tuple[List[float], float]:
    """One scale for the whole batch, never one per question, round or group; the weights are normalised to mean 1."""
    scale, norm = WC.std_scale(credits), mean(weights) or 1.0
    return [c / scale * w / norm for c, w in zip(credits, weights)], scale


def assign_credit(groups: Groups, worker, aggregator, cfg, state: CreditState, update: int) -> Tuple[List[Sample], Dict]:
    """worker: the model of the Workers, which carries the readings; aggregator: the frozen model behind the team score."""
    families = [family for group in groups for family in group]
    rollouts = [r for family in families for r in family]
    lines = executed_lines(groups)
    info: Dict = {}

    step_level = cfg.worker_credit == "step"
    measured = cfg.planner_credit == "state"        # the luck of every Worker; cfg.subtract_luck decides whether it is subtracted
    done = [ln for ln in lines if ln.block.steps]

    # ---- 1. team scores: with all the reports, without one of them, and with one of them alone ------------------
    removed = [(ln, r, left_out(r, ln, cfg.remove_dependents)) for ln in lines if ln.block.visible for r in ln.trajectories]
    end_keys, first_keys = [score_key(r) for r in rollouts], [score_key(r, rounds=1) for r in rollouts]
    loo_keys = [score_key(r, without=gone) for _, r, gone in removed]
    alone_keys = [alone_key(ln) for ln in done] if measured else []
    scorer = Scorer(aggregator)
    scorer.scores(end_keys + first_keys + loo_keys + alone_keys)
    for r, end, first in zip(rollouts, end_keys, first_keys):
        r.score, r.first_score = scorer.cache[end], scorer.cache[first]
    for ln in lines:
        ln.block.contribution = 0.0         # a report that is not shown to the Aggregator contributes nothing
    for (ln, r, _), key in zip(removed, loo_keys):
        # the report of a first-round Worker is part of several trajectories: the mean over them
        ln.block.contribution += (r.score - scorer.cache[key]) / len(ln.trajectories)
    for ln, key in zip(done, alone_keys):
        ln.block.alone = scorer.cache[key]

    # ---- 2. readings of the Workers' model ---------------------------------------------------------------------
    # Worker credit: the contribution of the report, predicted before every step and after the hand-off
    # Planner credit: the score of the report alone, predicted once before the Worker starts
    samples: List[Sample] = []              # one per Worker with its whole conversation, one per hand-off
    whole: Dict[int, Sample] = {}
    alone: Dict[int, Read] = {}
    along: Dict[int, List[Read]] = {}       # before each step, then after the hand-off
    for ln in done:
        b, key = ln.block, id(ln.block)
        whole[key] = Sample("worker", b.chat.ids)
        samples.append(whole[key])
        if step_level:
            hand = T.handoff_sample(b, ln.plans, ln.k, worker)
            whole[key].reads += T.step_reads(b, ln.plans, ln.k, worker)
            along[key] = whole[key].reads + hand.reads
            samples.append(hand)
        if measured:
            alone[key] = T.alone_read(b, worker)
            whole[key].reads.append(alone[key])
    value = {}
    if step_level or measured:
        value = {id(rd): v for s, values in zip(samples, worker.read(samples)) for rd, v in zip(s.reads, values)}
    for ln in done:
        b, key = ln.block, id(ln.block)
        b.readings = [value[id(rd)] for rd in along.get(key, [])]
        if b.readings and not b.visible:
            b.readings[-1] = 0.0            # a discarded report contributes nothing, and that is known exactly
        if measured:
            b.expected, alone[key].target = value[id(alone[key])], b.alone

    # ---- 3. Worker credit: one number per step -----------------------------------------------------------------
    lam = WC.annealed(update, cfg.warmup_updates, cfg.gae_lambda)
    w = WC.annealed(update, cfg.warmup_updates, cfg.terminal_weight)
    team_credit = {}                        # ablation: the team score of a trajectory relative to the others of its question
    for group in groups:
        members = [r for family in group for r in family]
        for r, a in zip(members, PC.group_relative([r.score for r in members])):
            team_credit[id(r)] = a
    mean_contribution = mean(ln.block.contribution for ln in done)
    for ln in done:
        b = ln.block
        if step_level:
            b.advantages, targets = WC.worker_credit(b.readings, b.contribution, b.status == E.FABRICATED,
                                                     lam, cfg.gamma, w, cfg.c_min)
            for rd, target in zip(along[id(b)], targets):
                rd.target = target
        elif cfg.worker_credit == "report":     # the ablations: every step of a Worker gets the same number
            b.advantages = [b.contribution - mean_contribution] * len(b.steps)
        else:
            b.advantages = [mean(team_credit[id(r)] for r in ln.trajectories)] * len(b.steps)
    steps = [(ln, step.completion, a) for ln in done for step, a in zip(ln.block.steps, ln.block.advantages)]
    adv, worker_scale = advantages([a for _, _, a in steps], [ln.weight for ln, _, _ in steps])
    for (ln, reply, _), a in zip(steps, adv):
        whole[id(ln.block)].replies.append((reply.start, reply.end, a))

    # ---- 4. Planner credit: each round against the plans written from the same state ---------------------------
    beta_fit = state.beta.beta() if measured else 0.0
    beta = beta_fit * state.beta_scale() if cfg.subtract_luck else 0.0
    luck = {id(ln.block): ln.block.alone - state.calib[ln.round].start(ln.block.expected) for ln in done} if measured else {}

    def round_luck(rd: T.Round) -> float:
        return sum(luck.get(id(b), 0.0) for b in rd.blocks)

    replies: List[Tuple[T.Round, int, float, float]] = []       # (what the Planner wrote, round, credit, weight)
    history: Tuple[List[List[float]], List[List[float]]] = ([], [])
    for group in groups:
        final = [[r.score for r in family] for family in group]
        stop = [family[0].first_score for family in group]
        d1 = [round_luck(family[0].rounds[0]) for family in group]
        d2 = [[sum(round_luck(rd) for rd in r.rounds[1:]) for r in family] for family in group]
        for kept, part in zip(history, PC.first_round_parts(final, stop, d1, d2, cfg.first_round_score)):
            kept.append(part)
        if cfg.planner_credit == "state":
            first, second = PC.plan_credits(final, stop, d1, d2, beta, cfg.first_round_score)
        else:
            second = [[team_credit[id(r)] for r in family] for family in group]
            first = [mean(a) for a in second]
        for family, a1, a2 in zip(group, first, second):
            replies.append((family[0].rounds[0], 0, a1, 1.0))
            for r, a in zip(family, a2):
                replies += [(rd, 1, a, 1.0 / len(family)) for rd in r.rounds[1:]]
    adv, planner_scale = advantages([a for _, _, a, _ in replies], [weight for _, _, _, weight in replies])
    samples += [Sample("planner", rd.chat.ids, [(rd.text.start, rd.text.end, a)]) for (rd, _, _, _), a in zip(replies, adv)]

    # ---- 5. history for the next update (never used for the current one) ---------------------------------------
    if measured:
        state.beta.add(*history)
        info["calibration"] = [c.add([(ln.block.expected, ln.block.alone) for ln in done if ln.round == t])
                               for t, c in enumerate(state.calib)]

    # ---- 6. diagnostics --------------------------------------------------------------------------------------------
    blocks = [ln.block for ln in lines]
    read = [b for b in blocks if b.readings and b.visible]
    second_rounds = [r.rounds[1] for r in rollouts if len(r.rounds) > 1]
    second_lines = [used for rd in second_rounds for used in rd.uses]
    firsts = [family[0].rounds[0] for family in families]
    info.update({
        "score_mean": mean(r.score for r in rollouts), "first_score_mean": mean(r.first_score for r in rollouts),
        "beta_fit": beta_fit, "beta": beta, "gae_lambda": lam, "terminal_weight": w,
        "lines_mean": [mean(len(rd.lines) for rd in rds) for rds in (firsts, second_rounds) if rds],
        "plans_cut": sum(not rd.text.stopped for rd in firsts + second_rounds),
        "worker_steps_cut": sum(not s.completion.stopped for b in blocks for s in b.steps),
        "status": {s: sum(b.status == s for b in blocks) for s in (E.VERIFIED, E.FABRICATED, E.UNSUPPORTED, E.EMPTY)},
        "contribution_mean": mean_contribution,
        "reading_vs_contribution": pearson([b.readings[-1] for b in read], [b.contribution for b in read]),
        "expected_vs_alone": pearson([ln.block.expected for ln in done], [ln.block.alone for ln in done]),
        "alone_mean": mean(ln.block.alone for ln in done), "luck_abs": mean(abs(d) for d in luck.values()),
        "worker_scale": worker_scale, "planner_scale": planner_scale,
        "planner_credit_abs": [mean(abs(a) for _, t, a, _ in replies if t == i) for i in range(cfg.rounds)],
        "planner_samples": len(replies), "worker_samples": len(steps), "value_samples": sum(len(s.reads) for s in samples),
        "aggregator_passes": scorer.calls,
        # how long the Workers really are: steps (the report included), tokens of the conversation, and how many were told to stop
        "steps": spread([len(ln.block.steps) for ln in done]), "tokens": spread([len(ln.block.chat.ids) for ln in done]),
        "forced": {why: sum(ln.block.forced == why for ln in done) for why in ("calls", "length")},
    })
    if second_rounds:
        info["second_round"] = {
            "done": mean(rd.done for rd in second_rounds), "malformed": mean(rd.meta["malformed"] for rd in second_rounds),
            "uses": mean(bool(used) for used in second_lines), "invalid_uses": sum(rd.meta["invalid_uses"] for rd in second_rounds),
            "same_outcome": mean(len({r.score for r in family}) == 1 for family in families)}
    return samples, info
