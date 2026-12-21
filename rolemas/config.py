"""All hyperparameters in one flat dataclass.

Order of precedence: dataclass defaults  <  JSON file (--config)  <  --set key=value on the command line.
configs/default.json repeats the defaults so that they can be read without opening this file; a unit test keeps the
two in sync. The values are listed with their meaning in the README section "Hyperparameters".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Iterable, Optional


@dataclass
class Config:
    # ---- team ------------------------------------------------------------------------------------------------
    rounds: int = 20               # most rounds of plan, execution and answer; the Planner ends the work earlier with DONE
    max_lines: int = 4             # K_max: most subtasks (lines) a plan may contain, in each round
    worker_tool_calls: int = 19    # tool calls a Worker may make; the next step must be its report, so at most 20 steps
    max_seq_tokens: int = 16384    # longest conversation of a Worker: it hands in its report before it gets longer
    search_topk: int = 3           # results returned per search
    passage_words: int = 120       # words of each search result shown to the Worker
    open_words: int = 400          # words shown when a Worker opens a result
    max_shown_tokens: int = 800    # what one tool call may show, for text in which words are long or not separated by spaces
    max_plan_tokens: int = 24576   # longest conversation of the Planner over all rounds; the work ends before it gets longer
    finding_words: int = 60        # words of a report's finding shown to the Planner (its quotes are not shown)
    max_new_plan: int = 256        # generation budgets (tokens): a plan or DONE
    max_new_report: int = 512      # every Worker turn (a tool call or the report)
    max_new_answer: int = 64
    # ---- sampling during training rollouts -------------------------------------------------------------------
    temperature: float = 1.0
    top_k: int = 20                # 0 disables the truncation; the update uses the same distribution
    # ---- batch -----------------------------------------------------------------------------------------------
    questions_per_update: int = 8  # P
    plans_per_question: int = 4    # G: root trajectories per question
    split_prob: float = 0.5        # chance that a root is split in two before a decision (once at most; surely at the last)
    train_workers: int = 512       # Worker conversations trained on per update, drawn at random when more were run
    updates: int = 90
    # ---- optimisation ----------------------------------------------------------------------------------------
    lr: float = 1e-6               # of the Workers, all parameters
    planner_lr: float = 1e-5       # of the Planner with LoRA (fewer than 6 GPUs); otherwise lr
    lora_rank: int = 16            # of the Planner's small matrices; in mixture-of-experts layers divided by the 8 experts of a token.
                                   # 0: train all parameters of the Planner, too (only for a small Planner)
    lora_alpha: float = 32.0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    ppo_epochs: int = 2            # optimiser steps per batch; the clip is active from the second one
    clip_eps: float = 0.2
    value_coef: float = 0.5        # weight of the reading regression loss
    train_tokens: int = 16384      # token budget of one training micro-batch (padded length x rows); longer ones go alone
    gen_tokens: int = 200000       # tokens x rows held in the KV cache during generation (0.15 MB each for a 4B model), and
                                   # the token budget of one scoring batch
    planner_gen_tokens: int = 100000  # the same for the Planner (0.1 MB each for SearchSwarm-30B-A3B)
    # ---- reading (two reserved tokens, SAPO style) -----------------------------------------------------------
    readout_plus: str = "<|box_start|>"
    readout_minus: str = "<|box_end|>"
    readout_scale: float = 1.0     # reading = scale * (logit[plus] - logit[minus])
    # ---- Worker credit ---------------------------------------------------------------------------------------
    worker_credit: str = "step"    # step | report (one number per report) | shared (team score)
    worker_baseline: str = "stop"  # what a report is compared with: stop (the team stops after this round, without it) | final
                                   # (it is left out of the finished trajectory: the usual leave-one-out, biased over several rounds)
    gae_lambda: float = 0.95
    gamma: float = 1.0
    terminal_weight: float = 0.2   # w: weight of (actual contribution - reading after hand-off)
    c_min: float = -1.0            # contribution recorded for a report with a fabricated quote
    warmup_updates: int = 8        # lambda and w start at 1 (Monte Carlo) and reach their values after this many updates
    # ---- Planner credit --------------------------------------------------------------------------------------
    planner_credit: str = "state"  # state (compared within the same state) | shared (the return of the trajectory)
    round_discount: float = 0.97   # the return is round_discount^(rounds - 1) * team score; 1: further rounds are free
    first_round_score: str = "final"  # final | stop (judge a first-round plan by the score right after the first round)
    subtract_luck: bool = True     # false: beta = 0, the Workers' luck is measured and logged but stays in the score
    beta_warmup: int = 8           # updates with beta = 0 before the first fit
    beta_window: int = 16          # past updates used for the least-squares fit of beta and for the drift check
    beta_max: float = 1.0
    n_buckets: int = 4             # subtask types = quantile bins of the expectation E_k (planner_ca.py)
    drift_z: float = 3.0           # a bucket has drifted when |mean of S_k - E_k| > z * standard error
    drift_min_count: int = 48      # ... and it holds at least this many subtasks in the window
    beta_shrink: float = 0.5       # beta is multiplied by this while a bucket drifts
    # ---- inference -------------------------------------------------------------------------------------------
    prune_threshold: Optional[float] = None  # drop a subtask before execution when E_k, its expected score alone, is below this
    # ---- bookkeeping -----------------------------------------------------------------------------------------
    seed: int = 1
    save_every: int = 10
    dev_every: int = 30
    dev_questions: int = 64

    # ------------------------------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def names(cls) -> Iterable[str]:
        return [f.name for f in fields(cls)]

    def update(self, values: Dict[str, Any]) -> "Config":
        known = set(self.names())
        for key, value in values.items():
            if key not in known:
                raise KeyError("unknown config key: {}".format(key))
            setattr(self, key, value)
        self.validate()
        return self

    def validate(self) -> None:
        assert self.worker_credit in ("step", "report", "shared"), self.worker_credit
        assert self.worker_baseline in ("stop", "final"), self.worker_baseline
        assert self.planner_credit in ("state", "shared"), self.planner_credit
        assert self.first_round_score in ("final", "stop"), self.first_round_score
        assert self.max_lines >= 1 and self.plans_per_question >= 2 and self.rounds >= 1 and self.train_workers >= 1
        assert 0.0 <= self.split_prob <= 1.0 and 0.0 < self.round_discount <= 1.0
        assert 0.0 <= self.gae_lambda <= 1.0 and 0.0 <= self.terminal_weight <= 1.0
        assert self.ppo_epochs >= 1 and self.n_buckets >= 1
        assert self.max_seq_tokens >= 4 * (self.max_new_report + self.max_shown_tokens), "too short for a few steps"


# How a team answers a question depends on these settings only; the others are about training, credit or memory.
ANSWERING = ("rounds", "max_lines", "worker_tool_calls", "max_seq_tokens", "search_topk", "passage_words", "open_words", "max_shown_tokens",
             "max_plan_tokens", "finding_words", "max_new_plan", "max_new_report", "max_new_answer", "temperature", "top_k",
             "readout_plus", "readout_minus", "readout_scale", "prune_threshold")
# A training run may be continued with other values of these.
MAY_CHANGE = ("updates", "train_tokens", "gen_tokens", "planner_gen_tokens", "save_every", "dev_every", "dev_questions")


def parse_value(text: str) -> Any:
    """'true' / 'none' / numbers / strings from a --set key=value argument."""
    low = text.strip().lower()
    if low in ("none", "null"):
        return None
    if low in ("true", "false"):
        return low == "true"
    try:
        return json.loads(text)
    except ValueError:
        return text


def load_config(path: Optional[str] = None, overrides: Optional[Iterable[str]] = None) -> Config:
    cfg = Config()
    if path:
        with open(path) as f:
            values = json.load(f)
        values.pop("_comment", None)
        cfg.update(values)
    values = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError("--set expects key=value, got {!r}".format(item))
        key, value = item.split("=", 1)
        values[key.strip()] = parse_value(value)
    return cfg.update(values)                   # checked once, after all of them are set
