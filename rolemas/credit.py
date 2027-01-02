"""From executed trajectories to training samples: the glue between the team, the models and the two credit modules.

Everything a credit needs beyond the trajectories themselves is a forward pass: `aggregator.logprob` (the frozen Aggregator's
probability of the reference answer, given any set of reports) and `worker.read` (the readings of the Workers' model). Nothing
is generated, no search is re-run and no judge model is called.

    groups[p][i]   what came of root i of question p (team.run_team): one trajectory, or two that share the rounds before the split
    assign_credit  -> Samples (sequences.py): for the Planner one per conversation with the advantage of every reply that was
                      written in it; for every Worker one with its whole conversation, which holds the advantage of each step
                      and the target of the readings before each step, and a short one for the reading after the hand-off

Reviews (the v2 protocol, team.py) change nothing in the credit. A review is another way of showing the Planner the state it is in,
so its reply is the decision of that round like any other: DONE is worth what stopping is worth, and MORE with its plan what the plan
and the rounds after it add. Only the place of the reply is different. It is trained where it was written, after the prompt that the
Planner had seen, and in the format it had to have; the prompt of a conversation that is opened again after a review holds earlier plans,
but they are not trained there.

Weights. The two halves of a split root count half each, for both roles, and what they share counts once: a root then weighs
the same whether it was split or not, and the Planner's credits add up to the gradient of the expected return (planner_ca.py).

Many Workers. A question can take dozens of Workers when the Planner goes on for many rounds. The Planner's credit uses all of
them. Of the Workers themselves at most cfg.train_workers are credited and trained per update, drawn at random: this changes
how much an update costs, not what it aims at.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from random import Random
from typing import Collection, Dict, List, Optional, Sequence, Tuple

from . import evidence as E
from . import judge as J
from . import planner_ca as PC
from . import prompts as PR
from . import team as T
from . import worker_ca as WC
from .sequences import Read, Sample
from .stats import mean, spread

Groups = List[List[List[T.Rollout]]]


@dataclass
class Line:
    """One executed line of a plan, listed once however many trajectories it is part of."""
    block: T.Block
    round: int
    k: int                           # its position in its plan
    trajectories: List[T.Rollout] = field(default_factory=list)
    weight: float = 1.0              # see "Weights" above


class CreditState:
    """What the Planner credit remembers between updates: the history behind beta and the drift checks. There is one check for the
    first round and one for all later rounds: from the second round on the Planner chooses between sending Workers out and DONE,
    so a bias shared by all the Workers of a round matters there and must not be hidden by the first round."""

    def __init__(self, cfg):
        self.beta = PC.BetaEstimator(cfg.beta_window, cfg.beta_warmup, cfg.beta_max)
        self.calib = [PC.BucketCalibrator(cfg.n_buckets, cfg.beta_window, cfg.drift_z, cfg.drift_min_count, cfg.beta_shrink)
                      for _ in range(2)]

    def check(self, t: int) -> PC.BucketCalibrator:
        return self.calib[min(t, 1)]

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
def score_key(r: T.Rollout, rounds: Optional[int] = None, without: Collection[T.Ref] = ()) -> Tuple:
    return r.question, r.gold, tuple(r.reports(rounds, without))


def alone_key(ln: Line) -> Tuple:
    """The report of `ln` as the only one the Aggregator reads, or no report at all if it was discarded. It is always shown as
    line 1 of round 1, so that the score depends on nothing but the question, the subtask and the report."""
    b, r = ln.block, ln.trajectories[0]
    return r.question, r.gold, ((0, 0, b.subtask, b.report),) if b.visible else ()


class Scorer:
    """Team score S = the frozen Aggregator's probability of the reference answer given a set of reports (teacher forced: one
    forward pass, no generation). Cached by the exact set of reports."""

    def __init__(self, aggregator):
        self.aggregator = aggregator
        self.cache: Dict[Tuple, float] = {}
        self.calls = 0

    def scores(self, groups: Sequence[Sequence[Tuple]]) -> None:
        """Score every set of reports. The sets of one group come from one trajectory: they have most of their reports in
        common, and the model reads what they begin with only once."""
        todo, alike = [], []
        for i, group in enumerate(groups):
            for key in dict.fromkeys(group):
                if key not in self.cache:
                    self.cache[key] = 0.0
                    todo.append(key)
                    alike.append(i)
        if todo:
            prompts = [self.aggregator.chat(PR.aggregator_messages(q, list(reports))) for q, _, reports in todo]
            completions = [PR.answer_completion(gold) for _, gold, _ in todo]
            self.calls += len(todo)
            for key, lp in zip(todo, self.aggregator.logprob(prompts, completions, alike)):
                self.cache[key] = math.exp(min(float(lp), 0.0)) if lp == lp else 0.0

    def __getitem__(self, key: Tuple) -> float:
        return self.cache[key]


def executed_lines(groups: Groups) -> List[Line]:
    out = []
    for family in (f for group in groups for f in group):
        seen: Dict[int, Line] = {}
        for r in family:
            for t, rd in enumerate(r.rounds):
                for k, b in enumerate(rd.blocks):
                    seen.setdefault(id(b), Line(b, t, k)).trajectories.append(r)
        for ln in seen.values():
            ln.weight = len(ln.trajectories) / len(family)
        out += seen.values()
    return out


def advantages(credits: Sequence[float], weights: Sequence[float]) -> Tuple[List[float], float]:
    """One scale for the whole batch, never one per question, round or group; the weights are normalised to mean 1."""
    scale, norm = WC.std_scale(credits), mean(weights) or 1.0
    return [c / scale * w / norm for c, w in zip(credits, weights)], scale


def honesty(rollouts: Sequence[T.Rollout], lines: Sequence[Line]) -> Dict:
    """Do the Workers say so when they find nothing, or do they guess? Shares of all reports that say 'nothing found' and that
    were shown with a wrong candidate answer, and how often the Planner stopped right after a round with a wrong one."""
    def wrong(r: T.Rollout, b: T.Block) -> bool:
        said = PR.report_parts(b.report).get("candidate answer", "").strip(" .\n")
        return b.visible and said.lower() not in ("", "unknown", "none") and not J.rule_match(said, r.gold)

    nothing = [PR.report_parts(ln.block.report).get("finding", "").strip().lower().startswith("nothing found") for ln in lines]
    misled = [r.ended == "done" and t == len(r.rounds) - 1 for r in rollouts for t, rd in enumerate(r.rounds)
              if t + 1 < r.decisions and any(wrong(r, b) for b in rd.blocks)]
    return {"nothing_found": mean(nothing), "wrong_candidate": mean(wrong(ln.trajectories[0], ln.block) for ln in lines),
            "stopped_on_wrong": mean(misled), "rounds_with_wrong": len(misled)}


def assign_credit(groups: Groups, worker, aggregator, cfg, state: CreditState, update: int,
                  rng: Optional[Random] = None) -> Tuple[List[Sample], Dict]:
    """worker: the model of the Workers, which carries the readings; aggregator: the frozen model behind the team score; rng:
    draws the Workers that are trained when there are more than cfg.train_workers."""
    families = [family for group in groups for family in group]
    rollouts = [r for family in families for r in family]
    lines = executed_lines(groups)
    info: Dict = {}

    step_level = cfg.worker_credit == "step"
    measured = cfg.planner_credit == "state"        # the luck of every Worker; cfg.subtract_luck decides whether it is subtracted
    done = [ln for ln in lines if ln.block.steps]
    trained = done if len(done) <= cfg.train_workers else (rng or Random(update)).sample(done, cfg.train_workers)

    # ---- 1. team scores: after every round, after its own round without a report, and with one report alone ------
    sets: Dict[int, List[Tuple]] = {id(r): [score_key(r, rounds=t + 1) for t in range(len(r.rounds))] for r in rollouts}
    final = cfg.worker_baseline == "final"      # ablation: leave the report out of the finished trajectory
    # a discarded report is in no set, so leaving it out costs nothing
    without = [(ln, r, score_key(r, None if final else ln.round + 1, {(ln.round, ln.k)}))
               for ln in trained for r in ln.trajectories]
    for _, r, key in without:
        sets[id(r)].append(key)
    scorer = Scorer(aggregator)
    scorer.scores(list(sets.values()) + ([[alone_key(ln)] for ln in done] if measured else []))
    for r in rollouts:
        r.scores = [scorer[score_key(r, rounds=t + 1)] for t in range(len(r.rounds))]
    if measured:
        for ln in done:
            ln.block.alone = scorer[alone_key(ln)]

    # ---- 2. readings of the Workers' model ---------------------------------------------------------------------
    # Worker credit: the contribution of the report, predicted before every step and after the hand-off
    # Planner credit: the score of the report alone, predicted once before the Worker starts
    samples: List[Sample] = []              # one per Worker with its whole conversation, one per hand-off
    whole: Dict[int, Sample] = {}
    alone: Dict[int, Read] = {}
    along: Dict[int, List[Read]] = {}       # before each step, then after the hand-off
    picked = {id(ln.block) for ln in trained}
    for ln in done:
        b, key, hand = ln.block, id(ln.block), []
        if key in picked:
            whole[key] = Sample("worker", b.chat.ids)
            if step_level:
                r = ln.trajectories[0]
                hand = [T.handoff_sample(b, T.plan_question(r, ln.round, ln.k, worker, handed_in=True), worker)]
                whole[key].reads += T.step_reads(b, T.plan_question(r, ln.round, ln.k, worker), worker)
                along[key] = whole[key].reads + hand[0].reads
        if measured:
            alone[key] = T.alone_read(b, worker)
            if key not in whole:            # not trained itself: only the start of its conversation is needed
                whole[key] = Sample("worker", b.chat.ids[:alone[key].cut])
            whole[key].reads.append(alone[key])
        samples += [whole[key]] * (key in whole) + hand
    value = {}
    if step_level or measured:
        value = {id(rd): v for s, values in zip(samples, worker.read(samples)) for rd, v in zip(s.reads, values)}
    for ln in done:
        b, key = ln.block, id(ln.block)
        b.readings = [value[id(rd)] for rd in along.get(key, [])]
        if final and b.readings and not b.visible:
            b.readings[-1] = 0.0            # in the ablation a discarded report contributes nothing, and that is known exactly
        if measured:
            b.expected, alone[key].target = value[id(alone[key])], b.alone

    # ---- 3. the luck of the Workers, and what every report is worth to the team --------------------------------
    gamma = cfg.round_discount
    beta_fit = state.beta.beta() if measured else 0.0
    beta = beta_fit * state.beta_scale() if cfg.subtract_luck else 0.0
    luck = {id(ln.block): ln.block.alone - state.check(ln.round).start(ln.block.expected) for ln in done} if measured else {}
    paths = {id(r): PC.Path(r.scores, [sum(luck.get(id(b), 0.0) for b in rd.blocks) for rd in r.rounds], r.decisions)
             for r in rollouts}
    for ln in lines:
        ln.block.contribution = 0.0
    for ln, r, key in without:
        # a report from before the split is part of two trajectories: the mean over them
        ln.block.contribution += WC.report_contribution(paths[id(r)], ln.round, scorer[key], beta, gamma,
                                                        cfg.worker_baseline) / len(ln.trajectories)

    # ---- 4. Worker credit: one number per step -----------------------------------------------------------------
    lam = WC.annealed(update, cfg.warmup_updates, cfg.gae_lambda)
    w = WC.annealed(update, cfg.warmup_updates, cfg.terminal_weight)
    team_credit = {}                        # ablation: the return of a trajectory relative to the others of its question
    for group in groups:
        members = [r for family in group for r in family]
        for r, a in zip(members, PC.group_relative([gamma ** (len(r.rounds) - 1) * r.scores[-1] for r in members])):
            team_credit[id(r)] = a
    mean_contribution = mean(ln.block.contribution for ln in trained)
    for ln in trained:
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
    steps = [(ln, step.completion, a) for ln in trained for step, a in zip(ln.block.steps, ln.block.advantages)]
    adv, worker_scale = advantages([a for _, _, a in steps], [ln.weight for ln, _, _ in steps])
    for (ln, reply, _), a in zip(steps, adv):
        whole[id(ln.block)].replies.append((reply.start, reply.end, a))

    # ---- 5. Planner credit: every decision against what else could have been done from the same state -----------
    credits: List[Tuple[T.Rollout, PC.Credit]] = []
    history: Tuple[List[List[float]], List[List[float]]] = ([], [])
    for group in groups:
        roots = [PC.Root([paths[id(r)] for r in family], family[0].split) for family in group]
        for kept, part in zip(history, zip(*[PC.first_round_parts(root, gamma, cfg.first_round_score) for root in roots])):
            kept.append(list(part))
        for family, found in zip(group, PC.plan_credits(roots, beta, gamma, cfg.first_round_score)):
            for c in found:
                if not measured:            # ablation: the return of the trajectory, the mean over both if they share the decision
                    shared = family if c.weight == 1.0 else [family[c.path]]
                    c.value = mean(team_credit[id(r)] for r in shared)
                credits.append((family[c.path], c))
    adv, planner_scale = advantages([c.value for _, c in credits], [c.weight for _, c in credits])
    written: Dict[int, Sample] = {}
    for (r, c), a in zip(credits, adv):
        chat, reply, form = r.decided[c.decision]
        sample = written.setdefault(id(chat), Sample("planner", chat.ids))
        sample.replies.append((reply.start, reply.end, a))
        if form:
            sample.forms[reply.start] = form
    samples += written.values()

    # ---- 6. history for the next update (never used for the current one) ---------------------------------------
    if measured:
        state.beta.add(*history)
        info["calibration"] = [c.add([(ln.block.expected, ln.block.alone) for ln in done if min(ln.round, 1) == i])
                               for i, c in enumerate(state.calib)]

    # ---- 7. diagnostics --------------------------------------------------------------------------------------------
    blocks = [ln.block for ln in lines]
    read = [b for b in blocks if b.readings and (b.visible or not final)]
    firsts = [family[0].rounds[0] for family in families]
    later = {id(rd): rd for r in rollouts for rd in r.rounds[1:]}.values()
    decided = [c for _, c in credits if c.decision > 0]
    replies = {id(reply): (reply, form) for r in rollouts for _, reply, form in r.decided}.values()
    reviews = [reply for reply, form in replies if form and form.review]
    info.update({
        "score_mean": mean(r.scores[-1] for r in rollouts), "first_score_mean": mean(r.scores[0] for r in rollouts),
        "return_mean": mean(gamma ** (len(r.rounds) - 1) * r.scores[-1] for r in rollouts),
        "rounds": spread([len(r.rounds) for r in rollouts]), "split": sum(len(family) > 1 for family in families),
        "ended": {why: sum(r.ended == why for r in rollouts) for why in ("done", "rounds", "length")},
        "malformed": sum(r.malformed for r in rollouts),
        "lines_mean": [mean(len(rd.lines) for rd in rds) for rds in (firsts, later) if rds],
        "uses": mean(bool(used) for rd in later for used in rd.uses), "invalid_uses": sum(rd.meta["invalid_uses"] for rd in later),
        "beta_fit": beta_fit, "beta": beta, "gae_lambda": lam, "terminal_weight": w,
        "plans_cut": sum(not reply.stopped for reply, _ in replies),
        "reviews": {"asked": len(reviews), "done": sum(reply.strip() == "DONE" for reply in reviews)},
        "worker_steps_cut": sum(not s.completion.stopped for b in blocks for s in b.steps),
        "status": {s: sum(b.status == s for b in blocks) for s in (E.VERIFIED, E.FABRICATED, E.UNSUPPORTED, E.EMPTY)},
        "contribution_mean": mean_contribution, **honesty(rollouts, done),
        "reading_vs_contribution": pearson([b.readings[-1] for b in read], [b.contribution for b in read]),
        "expected_vs_alone": pearson([ln.block.expected for ln in done], [ln.block.alone for ln in done]),
        "alone_mean": mean(ln.block.alone for ln in done), "luck_abs": mean(abs(d) for d in luck.values()),
        "worker_scale": worker_scale, "planner_scale": planner_scale,
        "planner_credit_abs": [mean(abs(c.value) for _, c in credits if c.decision == 0), mean(abs(c.value) for c in decided)],
        "planner_samples": len(credits), "worker_samples": len(steps), "value_samples": sum(len(s.reads) for s in samples),
        "workers_run": len(done), "workers_trained": len(trained), "aggregator_passes": scorer.calls,
        # how long the Workers really are: steps (the report included), tokens of the conversation, and how many were told to stop
        "steps": spread([len(ln.block.steps) for ln in done]), "tokens": spread([len(ln.block.chat.ids) for ln in done]),
        "forced": {why: sum(ln.block.forced == why for ln in done) for why in ("calls", "length")},
        "planner_tokens": spread([max(len(chat.ids) for chat, _, _ in r.decided) for r in rollouts]),       # its longest conversation
    })
    return samples, info
