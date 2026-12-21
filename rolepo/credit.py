"""From executed trajectories to training samples: the glue between the team, the models and the two credit modules.

Everything a credit needs beyond the trajectories themselves is a forward pass: `aggregator.logprob` (the frozen Aggregator's
probability of the reference answer) and `worker.read` (the reading of a Worker). Nothing is generated, no search is re-run
and no judge model is called.

    groups[p][i]   the continuations of first-round plan i of question p (team.run_team): trajectories that share rounds[0]
    assign_credit  -> PolicySample (prompt, token ids, advantage) for every reply of the Planner and every Worker step,
                      ValueSample (reading context, target) for every reading

Every sample carries the tokens that were sampled, with the end token only if it was sampled.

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
from .generation import sampled_tokens

Groups = List[List[List[T.Rollout]]]


@dataclass
class PolicySample:
    prompt: str
    completion: str      # text, for logs and tests
    tokens: Tuple[int, ...]
    advantage: float
    role: str            # planner | worker


@dataclass
class ValueSample:
    context: str
    target: float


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


def mean(values: Sequence[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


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


def handoff_value(block: T.Block) -> float:
    """What a Worker is worth once it has handed in: the reading after the hand-off, or exactly 0 when its report
    was discarded and so cannot have moved the team score."""
    return block.readings[-1] if block.visible else 0.0


def advantages(credits: Sequence[float], weights: Sequence[float]) -> Tuple[List[float], float]:
    """One scale for the whole batch, never one per question, round or group; the weights are normalised to mean 1."""
    scale, norm = WC.std_scale(credits), mean(weights) or 1.0
    return [c / scale * w / norm for c, w in zip(credits, weights)], scale


def assign_credit(groups: Groups, worker, aggregator, cfg, state: CreditState, update: int,
                  source: str = "web") -> Tuple[List[PolicySample], List[ValueSample], Dict]:
    """worker: the model of the Workers, which carries the readings; aggregator: the frozen model behind the team score."""
    families = [family for group in groups for family in group]
    rollouts = [r for family in families for r in family]
    lines = executed_lines(groups)
    info: Dict = {}

    # ---- 1. team scores, and the leave-one-out contribution of every report ------------------------------------
    removed = [(ln, r, left_out(r, ln, cfg.remove_dependents)) for ln in lines if ln.block.visible for r in ln.trajectories]
    end_keys, first_keys = [score_key(r) for r in rollouts], [score_key(r, rounds=1) for r in rollouts]
    loo_keys = [score_key(r, without=gone) for _, r, gone in removed]
    scorer = Scorer(aggregator)
    scorer.scores(end_keys + first_keys + loo_keys)
    for r, end, first in zip(rollouts, end_keys, first_keys):
        r.score, r.first_score = scorer.cache[end], scorer.cache[first]
    for ln in lines:
        ln.block.contribution = 0.0         # a report that is not shown to the Aggregator contributes nothing
    for (ln, r, _), key in zip(removed, loo_keys):
        # the report of a first-round Worker is part of several trajectories: the mean over them
        ln.block.contribution += (r.score - scorer.cache[key]) / len(ln.trajectories)

    # ---- 2. readings: before every step and after the hand-off, with the plans in the read message ------------
    contexts: List[str] = []
    spans = []
    for ln in lines:
        b = ln.block
        if not b.steps:
            continue
        ctx = T.step_read_contexts(ln.plans, ln.k, b, worker.chat)
        ctx.append(T.handoff_read_context(ln.question, ln.plans, ln.k, b, worker.chat, cfg, source))
        spans.append((ln, len(contexts), len(ctx)))
        contexts += ctx
    use_readings = cfg.worker_credit == "step" or (cfg.planner_credit == "state" and cfg.use_reading_correction)
    values = worker.read(contexts) if (use_readings and contexts) else [0.0] * len(contexts)
    for ln, start, n in spans:
        b = ln.block
        b.readings = [float(v) for v in values[start:start + n]]
        if not b.visible:
            b.readings[-1] = 0.0            # a discarded report contributes nothing, and that is known exactly

    # ---- 3. Worker credit: one number per step -----------------------------------------------------------------
    lam = WC.annealed(update, cfg.warmup_updates, cfg.gae_lambda)
    w = WC.annealed(update, cfg.warmup_updates, cfg.terminal_weight)
    team_credit = {}                        # ablation: the team score of a trajectory relative to the others of its question
    for group in groups:
        members = [r for family in group for r in family]
        for r, a in zip(members, PC.group_relative([r.score for r in members])):
            team_credit[id(r)] = a
    value_samples: List[ValueSample] = []
    done = [ln for ln, _, _ in spans]
    mean_contribution = mean(ln.block.contribution for ln in done)
    for ln, start, n in spans:
        b = ln.block
        adv, targets = WC.worker_credit(b.readings, b.contribution, b.status == E.FABRICATED, lam, cfg.gamma, w, cfg.c_min)
        if cfg.worker_credit == "report":
            adv = [b.contribution - mean_contribution] * len(b.steps)
        elif cfg.worker_credit == "shared":
            adv = [mean(team_credit[id(r)] for r in ln.trajectories)] * len(b.steps)
        b.advantages = adv
        if use_readings:
            value_samples += [ValueSample(c, t) for c, t in zip(contexts[start:start + n], targets)]
    steps = [(ln, s, a) for ln in done for s, a in zip(ln.block.steps, ln.block.advantages)]
    adv, worker_scale = advantages([a for _, _, a in steps], [ln.weight for ln, _, _ in steps])
    policy_samples = [PolicySample(s.prompt, s.completion, sampled_tokens(s.completion), a, "worker")
                      for (_, s, _), a in zip(steps, adv)]

    # ---- 4. Planner credit: each round against the plans written from the same state ---------------------------
    corrected = cfg.planner_credit == "state" and cfg.use_reading_correction
    beta_fit = state.beta.beta() if corrected else 0.0
    beta = beta_fit * state.beta_scale()
    luck = {id(ln.block): PC.planner_diff(state.calib[ln.round].start(ln.block.readings[0]), handoff_value(ln.block))
            for ln in done}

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
    policy_samples += [PolicySample(rd.prompt, str(rd.text), sampled_tokens(rd.text), a, "planner")
                       for (rd, _, _, _), a in zip(replies, adv)]

    # ---- 5. history for the next update (never used for the current one) ---------------------------------------
    if corrected:
        state.beta.add(*history)
        info["calibration"] = [c.add([(ln.block.readings[0], handoff_value(ln.block)) for ln in done if ln.round == t])
                               for t, c in enumerate(state.calib)]

    # ---- 6. diagnostics --------------------------------------------------------------------------------------------
    blocks = [ln.block for ln in lines]
    shown = [b for b in blocks if b.steps and b.visible]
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
        "reading_vs_contribution": pearson([b.readings[-1] for b in shown], [b.contribution for b in shown]),
        "reading_diff_abs": mean(abs(d) for d in luck.values()),
        "worker_scale": worker_scale, "planner_scale": planner_scale,
        "planner_credit_abs": [mean(abs(a) for _, t, a, _ in replies if t == i) for i in range(cfg.rounds)],
        "planner_samples": len(replies), "worker_samples": len(steps), "value_samples": len(value_samples),
        "aggregator_passes": scorer.calls,
    })
    if second_rounds:
        info["second_round"] = {
            "done": mean(rd.done for rd in second_rounds), "malformed": mean(rd.meta["malformed"] for rd in second_rounds),
            "uses": mean(bool(used) for used in second_lines), "invalid_uses": sum(rd.meta["invalid_uses"] for rd in second_rounds),
            "same_outcome": mean(len({r.score for r in family}) == 1 for family in families)}
    return policy_samples, value_samples, info
