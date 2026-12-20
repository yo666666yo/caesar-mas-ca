"""From executed rollouts to training samples: the glue between the team, the model and the two credit modules.

Everything a credit needs beyond the rollouts themselves is a forward pass: `policy.logprob` (the Aggregator's
probability of the reference answer), `policy.read` (the reading of a Worker) and `planner.sample_logprob` (the Planner's
probability of a plan). Nothing is generated, no search is re-run and no judge model is called.

    groups[p]      the G plans the Planner wrote for question p, each executed once (team.Rollout)
    assign_credit  -> PolicySample (prompt, token ids, advantage) for every Planner plan and every Worker step,
                      ValueSample (reading context, target) for every reading

Two models: `policy` plays the Workers and the Aggregator and carries the readings; `planner` writes the plans. They may be
the same object. `policy` only needs chat(messages), read(contexts) and logprob(prompts, texts); `planner` only needs
sample_logprob(prompts, token ids) and completion_ids(text), so this file is tested on CPU with stand-in models.

Every sample carries the tokens it is trained on. For a Worker step and an executed plan they are the sampled tokens,
with the end token only if it was sampled; for a recombined plan they are its canonical rendering + end token, the
same tokens whose probability decided whether the chain entered it.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import evidence as E
from . import planner_ca as PC
from . import prompts as PR
from . import team as T
from . import worker_ca as WC
from .generation import sampled_tokens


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


class CreditState:
    """What the Planner credit remembers between updates: the history behind beta and the per-type drift check."""

    def __init__(self, cfg):
        self.beta = PC.BetaEstimator(cfg.beta_window, cfg.beta_warmup, cfg.beta_max)
        self.calib = PC.BucketCalibrator(cfg.n_buckets, cfg.beta_window, cfg.drift_z, cfg.drift_min_count,
                                         cfg.beta_shrink)

    def state(self) -> Dict:
        return {"beta": self.beta.state(), "calib": self.calib.state()}

    def load_state(self, state: Dict) -> None:
        self.beta.load_state(state["beta"])
        self.calib.load_state(state["calib"])


def derive_seed(*parts) -> int:
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:12], 16)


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


class Scorer:
    """Team score S = the Aggregator's probability of the reference answer given a set of reports (teacher
    forced: one forward pass, no generation). Cached by the exact report set."""

    def __init__(self, policy):
        self.policy = policy
        self.cache: Dict[Tuple, float] = {}
        self.calls = 0

    def scores(self, keys: Sequence[Tuple[str, str, Tuple]]) -> List[float]:
        """keys: (question, reference answer, ((line, subtask, report), ...))."""
        todo = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if todo:
            prompts = [self.policy.chat(PR.aggregator_messages(q, list(reports))) for q, _, reports in todo]
            completions = [PR.answer_completion(gold) for _, gold, _ in todo]
            self.calls += len(todo)
            for k, lp in zip(todo, self.policy.logprob(prompts, completions)):
                self.cache[k] = math.exp(min(float(lp), 0.0)) if lp == lp else 0.0
        return [self.cache[k] for k in keys]


def handoff_value(block: T.Block) -> float:
    """What a Worker is worth once it has handed in: the reading after the hand-off, or exactly 0 when its report
    was discarded and so cannot have moved the team score."""
    return block.readings[-1] if block.visible else 0.0


def assign_credit(groups: List[List[T.Rollout]], policy, cfg, state: CreditState, update: int,
                  source: str = "web", planner=None) -> Tuple[List[PolicySample], List[ValueSample], Dict]:
    """policy: the model of the Workers and the Aggregator; planner: the model of the Planner (default: the same)."""
    planner = planner or policy
    chat = policy.chat
    scorer = Scorer(policy)
    rollouts = [r for group in groups for r in group]
    info: Dict = {}

    # ---- 1. team score of every plan, and of every plan with one report removed --------------------------------
    full_keys = [(r.question, r.gold, tuple(r.reports())) for r in rollouts]
    loo_index, loo_keys = [], []
    for i, r in enumerate(rollouts):
        for k, b in enumerate(r.blocks):
            if b.visible:
                loo_index.append((i, k))
                loo_keys.append((r.question, r.gold, tuple(r.reports(without=k))))
    all_scores = scorer.scores(full_keys + loo_keys)
    for r, s in zip(rollouts, all_scores):
        r.score = s
        for b in r.blocks:
            b.contribution = 0.0            # a report that is not shown to the Aggregator contributes nothing
    for (i, k), s_without in zip(loo_index, all_scores[len(rollouts):]):
        rollouts[i].blocks[k].contribution = rollouts[i].score - s_without

    # ---- 2. readings: before every step and after the hand-off, with the Worker's own plan in the suffix -----
    contexts: List[str] = []
    spans = []
    for r in rollouts:
        for k, b in enumerate(r.blocks):
            if not b.steps:
                continue
            ctx = T.step_read_contexts(r.lines, k, b, chat) + [T.handoff_read_context(r.question, r.lines, k, b,
                                                                                      chat, cfg, source)]
            spans.append((b, len(contexts), len(ctx)))
            contexts += ctx
    use_readings = cfg.worker_credit == "caesar" or (cfg.planner_credit == "caesar" and cfg.use_reading_correction)
    values = policy.read(contexts) if (use_readings and contexts) else [0.0] * len(contexts)
    block_contexts = {}
    for b, start, n in spans:
        b.readings = [float(v) for v in values[start:start + n]]
        if not b.visible:
            b.readings[-1] = 0.0        # a discarded report contributes nothing, and that is known exactly
        block_contexts[id(b)] = contexts[start:start + n]

    # ---- 3. Worker credit: one number per step -----------------------------------------------------------------
    lam = WC.annealed(update, cfg.warmup_updates, cfg.gae_lambda)
    w = WC.annealed(update, cfg.warmup_updates, cfg.terminal_weight)
    value_samples: List[ValueSample] = []
    team_credit = {}
    for group in groups:
        for r, a in zip(group, PC.group_relative([r.score for r in group])):
            team_credit[id(r)] = a
    done_blocks = [b for b, _, _ in spans]
    mean_contribution = sum(b.contribution for b in done_blocks) / max(1, len(done_blocks))
    for r in rollouts:
        for b in r.blocks:
            if not b.steps:
                continue
            adv, targets = WC.worker_credit(b.readings, b.contribution, b.status == E.FABRICATED, lam,
                                            cfg.gamma, w, cfg.c_min)
            if cfg.worker_credit == "report":
                adv = [b.contribution - mean_contribution] * len(b.steps)
            elif cfg.worker_credit == "shared":
                adv = [team_credit[id(r)]] * len(b.steps)
            b.advantages = adv
            if use_readings:
                value_samples += [ValueSample(c, t) for c, t in zip(block_contexts[id(b)], targets)]
    worker_scale = WC.std_scale([a for b in done_blocks for a in b.advantages])
    policy_samples = [PolicySample(s.prompt, s.completion, sampled_tokens(s.completion), a / worker_scale, "worker")
                      for b in done_blocks for s, a in zip(b.steps, b.advantages)]

    # ---- 4. Planner credit ---------------------------------------------------------------------------------------
    caesar = cfg.planner_credit == "caesar"
    beta_fit = state.beta.beta() if (caesar and cfg.use_reading_correction) else 0.0
    beta = beta_fit * state.calib.beta_scale
    read_cache: Dict[Tuple, Tuple[float, float]] = {}
    for p, group in enumerate(groups):
        for g, r in enumerate(group):
            for k, b in enumerate(r.blocks):
                if b.steps:
                    read_cache[(p, g, k, tuple(r.lines))] = (b.readings[0], b.readings[-1])
    reread = [0]

    def plan_lines(p: int, content: PC.Content) -> Tuple[str, ...]:
        return tuple(groups[p][src].blocks[k].subtask for src, k in content)

    def diffs_of(p: int, content: PC.Content) -> List[float]:
        lines = plan_lines(p, content)
        out = []
        for src, k in content:
            b = groups[p][src].blocks[k]
            pair = read_cache.get((p, src, k, lines)) or read_cache.get((p, src, k, tuple(groups[p][src].lines)))
            if pair is None:            # a line that was never executed has no reading and no luck to remove
                out.append(0.0)
                continue
            hand = pair[1] if b.visible else 0.0
            out.append(PC.planner_diff(state.calib.start(pair[0]), hand))
        return out

    def y_fn(items: List[Tuple[int, PC.Content]]) -> List[float]:
        keys = []
        for p, content in items:
            reports = tuple((k, groups[p][src].blocks[k].subtask, groups[p][src].blocks[k].report)
                            for src, k in content if groups[p][src].blocks[k].visible)
            keys.append((groups[p][0].question, groups[p][0].gold, reports))
        scores = scorer.scores(keys)
        if beta == 0.0:
            return scores
        if cfg.reread_under_pairing:
            todo, ctx, queued = [], [], set()
            for p, content in items:
                lines = plan_lines(p, content)
                for src, k in content:
                    key = (p, src, k, lines)
                    b = groups[p][src].blocks[k]
                    if key in read_cache or not b.steps or key in queued:
                        continue
                    q = groups[p][0].question
                    queued.add(key)
                    todo.append(key)
                    ctx.append(T.start_read_context(q, lines, k, b.subtask, chat, cfg, source))
                    ctx.append(T.handoff_read_context(q, lines, k, b, chat, cfg, source))
            if todo:
                vals = policy.read(ctx)
                reread[0] += len(todo)
                for i, key in enumerate(todo):
                    read_cache[key] = (float(vals[2 * i]), float(vals[2 * i + 1]))
        return [PC.corrected_score(s, diffs_of(p, content), beta) for s, (p, content) in zip(scores, items)]

    def logp_fn(items: List[Tuple[int, PC.Content]]) -> List[float]:
        tokens = [plan_tokens(p, content) for p, content in items]
        lps = planner.sample_logprob([groups[p][0].plan_prompt for p, _ in items], tokens)
        # a plan longer than the generation limit can never be sampled whole
        return [lp if len(t) <= cfg.max_new_planner else float("-inf") for lp, t in zip(lps, tokens)]

    for r in rollouts:
        r.canonical = sampled_tokens(r.plan_text) == planner.completion_ids(PR.render_plan(r.lines))
    token_cache: Dict[Tuple[int, PC.Content], Tuple[int, ...]] = {}

    def plan_tokens(p: int, content: PC.Content) -> Tuple[int, ...]:
        """The executed plan's own sampled tokens, or the canonical tokens of a recombined plan."""
        if (p, content) not in token_cache:
            token_cache[(p, content)] = planner.completion_ids(PR.render_plan(plan_lines(p, content)))
        return token_cache[(p, content)]

    chains = [PC.SwapChain([len(r.blocks) for r in group], cfg.max_lines, derive_seed(cfg.seed, update, p),
                           frozen=[g for g, r in enumerate(group) if not r.canonical])
              for p, group in enumerate(groups)]
    own = [ch.contents() for ch in chains]
    for p, group in enumerate(groups):
        for ct, r in zip(own[p], group):
            token_cache[(p, ct)] = sampled_tokens(r.plan_text)
    n_steps = cfg.n_swaps if (caesar and cfg.use_swap) else 0
    coefs, chain_stats = PC.run_chains(chains, n_steps, logp_fn, y_fn, use_weights=cfg.joint_prob_weights)
    own_y = [y_fn([(p, ct) for ct in own[p]]) for p in range(len(groups))]
    own_credit = [a for ys in own_y for a in PC.group_relative(ys)]
    planner_scale = WC.std_scale(own_credit)
    n_planner = 0
    for p, coef in enumerate(coefs):
        merged: Dict[Tuple[int, ...], float] = {}
        texts: Dict[Tuple[int, ...], str] = {}
        for content, c in coef.items():
            tokens = plan_tokens(p, content)
            merged[tokens] = merged.get(tokens, 0.0) + c * len(groups[p])
            texts[tokens] = PR.render_plan(plan_lines(p, content))
        for tokens, c in merged.items():
            policy_samples.append(PolicySample(groups[p][0].plan_prompt, texts[tokens], tokens, c / planner_scale,
                                               "planner"))
            n_planner += 1

    # ---- 5. history for the next update (never used for the current one) ---------------------------------------
    own_diffs = [[sum(diffs_of(p, ct)) for ct in own[p]] for p in range(len(groups))]
    if caesar and cfg.use_reading_correction and use_readings:
        state.beta.add([[r.score for r in group] for group in groups], own_diffs)
        info["calibration"] = state.calib.add([(b.readings[0], handoff_value(b)) for b in done_blocks])

    # ---- 6. diagnostics --------------------------------------------------------------------------------------------
    statuses = [b.status for r in rollouts for b in r.blocks]
    info.update({
        "score_mean": sum(r.score for r in rollouts) / max(1, len(rollouts)),
        "beta_fit": beta_fit, "beta": beta, "gae_lambda": lam, "terminal_weight": w,
        "lines_mean": sum(len(r.blocks) for r in rollouts) / max(1, len(rollouts)),
        "plan_canonical": sum(r.canonical for r in rollouts) / max(1, len(rollouts)),
        "plans_cut": sum(not r.plan_text.stopped for r in rollouts),
        "worker_steps_cut": sum(not s.completion.stopped for b in done_blocks for s in b.steps),
        "status": {s: statuses.count(s) for s in (E.VERIFIED, E.FABRICATED, E.UNSUPPORTED, E.EMPTY)},
        "contribution_mean": mean_contribution,
        "reading_vs_contribution": pearson([b.readings[-1] for b in done_blocks if b.visible],
                                           [b.contribution for b in done_blocks if b.visible]),
        "reading_diff_abs": sum(abs(d) for ds in own_diffs for d in ds) / max(1, sum(len(ds) for ds in own_diffs)),
        "worker_scale": worker_scale, "planner_scale": planner_scale,
        "swap": chain_stats, "planner_samples": n_planner, "worker_samples": len(policy_samples) - n_planner,
        "value_samples": len(value_samples), "aggregator_passes": scorer.calls, "pairing_rereads": reread[0],
    })
    return policy_samples, value_samples, info
