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
    max_lines: int = 4             # K_max: most subtasks (lines) a plan may contain
    worker_tool_calls: int = 4     # tool calls a Worker may make; the next step must be its report
    search_topk: int = 3           # results returned per search
    passage_words: int = 120       # words of each search result shown to the Worker
    open_words: int = 400          # words shown when a Worker opens a result
    max_new_planner: int = 192     # generation budgets (tokens)
    max_new_report: int = 320      # every Worker turn (a tool call or the report)
    max_new_answer: int = 64
    # ---- sampling during training rollouts -------------------------------------------------------------------
    temperature: float = 1.0
    top_k: int = 20                # 0 disables the truncation; swaps and the update use the same distribution
    # ---- batch -----------------------------------------------------------------------------------------------
    questions_per_update: int = 8  # P
    plans_per_question: int = 8    # G: plans the Planner writes per question, each executed once
    updates: int = 90
    # ---- optimisation ----------------------------------------------------------------------------------------
    lr: float = 1e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    ppo_epochs: int = 2            # optimiser steps per batch; the clip is active from the second one
    clip_eps: float = 0.2
    value_coef: float = 0.5        # weight of the reading regression loss
    train_tokens: int = 16384      # token budget of one training micro-batch (padded length x rows)
    gen_tokens: int = 128000       # token budget of one generation / scoring micro-batch
    max_seq_tokens: int = 8192     # longer training sequences are skipped (and counted in the log)
    # ---- reading (two reserved tokens, SAPO style) -----------------------------------------------------------
    readout_plus: str = "<|box_start|>"
    readout_minus: str = "<|box_end|>"
    readout_scale: float = 1.0     # reading = scale * (logit[plus] - logit[minus])
    # ---- Worker credit ---------------------------------------------------------------------------------------
    worker_credit: str = "caesar"  # caesar | report (one leave-one-out number per report) | shared (team score)
    gae_lambda: float = 0.95
    gamma: float = 1.0
    terminal_weight: float = 0.2   # w: weight of (actual contribution - reading after hand-off)
    c_min: float = -1.0            # contribution recorded for a report with a fabricated quote
    warmup_updates: int = 8        # lambda and w start at 1 (Monte Carlo) and reach their values after this many updates
    # ---- Planner credit --------------------------------------------------------------------------------------
    planner_credit: str = "caesar"  # caesar | shared (group-relative team score, no correction, no swaps)
    use_reading_correction: bool = True
    beta_warmup: int = 8           # updates with beta = 0 before the first fit
    beta_window: int = 16          # past updates used for the least-squares fit of beta and for the drift check
    beta_max: float = 1.0
    n_buckets: int = 4             # subtask types = quantile bins of the start reading
    drift_z: float = 3.0           # a bucket has drifted when |mean reading difference| > z * standard error
    drift_min_count: int = 48      # ... and it holds at least this many subtasks in the window
    beta_shrink: float = 0.5       # beta is multiplied by this while a bucket drifts
    use_swap: bool = True          # swap same-position (subtask, report) blocks between sibling plans
    n_swaps: int = 32              # M: Metropolis swap proposals per question
    joint_prob_weights: bool = True   # False: every valid swap is accepted (ablation)
    reread_under_pairing: bool = True  # re-read start / hand-off readings with the recombined plan in the suffix
    # ---- inference -------------------------------------------------------------------------------------------
    prune_threshold: Optional[float] = None  # drop a subtask before execution when its start reading is below this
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
        assert self.worker_credit in ("caesar", "report", "shared"), self.worker_credit
        assert self.planner_credit in ("caesar", "shared"), self.planner_credit
        assert self.max_lines >= 1 and self.plans_per_question >= 2
        assert 0.0 <= self.gae_lambda <= 1.0 and 0.0 <= self.terminal_weight <= 1.0
        assert self.ppo_epochs >= 1 and self.n_buckets >= 1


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
    for item in overrides or []:
        if "=" not in item:
            raise ValueError("--set expects key=value, got {!r}".format(item))
        key, value = item.split("=", 1)
        cfg.update({key.strip(): parse_value(value)})
    cfg.validate()
    return cfg
