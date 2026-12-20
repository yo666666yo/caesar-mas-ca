"""Planner -> parallel Workers -> Aggregator, with every policy decision logged for credit assignment.

  Planner     reads the question and writes at most max_lines subtasks, one per numbered line, then stops.
  Worker      one per line, in parallel, sees the question and its own line only. Each step it calls a tool
              (<search> or <open>) or hands in its <report>, which must quote its evidence word for word.
  Aggregator  reads the question and the reports that passed the evidence check and writes <answer>...</answer>.

This module has no torch dependency: the model is passed in as two callables, `generate(prompts, max_new, greedy)`
and `chat(messages)`, and the tools as an object with `search(queries, k)` and `open(ids, words)`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import evidence as E
from . import prompts as PR
from .generation import Generated

GenerateFn = Callable[[List[str], int, bool], List[Generated]]     # text + sampled tokens + stop reason
ChatFn = Callable[[List[Dict]], str]


# ---- data ---------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    """One Worker turn. `n_messages` is the length of the conversation the model saw before it replied."""
    n_messages: int
    prompt: str
    completion: str                 # as returned by generate(): carries the sampled tokens (Generated)
    kind: str                       # search | open | report


@dataclass
class Block:
    """One line of a plan together with its execution."""
    subtask: str
    messages: List[Dict] = field(default_factory=list)
    steps: List[Step] = field(default_factory=list)
    shown: List[str] = field(default_factory=list)      # every passage the Worker was shown (for the evidence check)
    shown_ids: List[str] = field(default_factory=list)
    report: str = ""
    status: str = E.EMPTY
    pruned: bool = False
    # filled by the credit code
    readings: List[float] = field(default_factory=list)  # V[0..T]: before each step, then after the hand-off
    contribution: float = 0.0
    advantages: List[float] = field(default_factory=list)

    @property
    def visible(self) -> bool:
        """True when the report is shown to the Aggregator."""
        return self.status == E.VERIFIED and not self.pruned

    @property
    def tool_calls(self) -> int:
        return sum(1 for s in self.steps if s.kind != "report")


@dataclass
class Rollout:
    """One plan for one question, executed once."""
    qid: str
    question: str
    gold: str
    plan_prompt: str = ""
    plan_text: str = ""             # what the Planner generated, with its sampled tokens (Generated)
    lines: List[str] = field(default_factory=list)
    canonical: bool = False         # the sampled tokens are exactly the canonical rendering + end token (credit.py)
    blocks: List[Block] = field(default_factory=list)
    answer_prompt: str = ""
    answer_text: str = ""
    score: float = 0.0              # Aggregator's probability of the reference answer
    meta: Dict = field(default_factory=dict)

    def reports(self, without: Optional[int] = None) -> List[Tuple[int, str, str]]:
        return [(k, b.subtask, b.report) for k, b in enumerate(self.blocks) if b.visible and k != without]


# ---- parsing ------------------------------------------------------------------------------------------------------
def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?(?:</think>|$)", "", text or "", flags=re.S).strip()


def parse_plan(text: str, max_lines: int) -> List[str]:
    lines = []
    for raw in strip_thinking(text).splitlines():
        m = re.match(r"^\s*\d+\s*[.)]\s*(.+?)\s*$", raw)
        if m:
            lines.append(" ".join(m.group(1).split()))
    return lines[:max_lines]


def parse_tag(text: str, tag: str) -> Optional[str]:
    found = re.findall(r"<{0}>(.*?)</{0}>".format(tag), text or "", flags=re.S | re.I)
    value = found[0].strip() if found else ""
    return value or None


def parse_report(text: str) -> Optional[str]:
    found = re.findall(r"<report>(.*?)(?:</report>|$)", text or "", flags=re.S | re.I)
    return found[-1].strip() if found and found[-1].strip() else None


def extract_answer(text: str) -> Optional[str]:
    found = re.findall(r"<answer>(.*?)(?:</answer>|$)", strip_thinking(text), flags=re.S | re.I)
    return found[-1].strip() if found and found[-1].strip() else None


def format_hits(hits: Sequence[Dict], words: int) -> str:
    out = []
    for h in hits:
        out.append("[{}] {}\n{}".format(h.get("docid", ""), h.get("title") or "", clip_words(h.get("text"), words)).strip())
    return "\n\n".join(out) if out else "(no results)"


def clip_words(text: Optional[str], words: int) -> str:
    parts = (text or "").split()
    return " ".join(parts[:words]) + (" ..." if len(parts) > words else "")


# ---- Planner -------------------------------------------------------------------------------------------------------
def run_planner(rollouts: List[Rollout], generate: GenerateFn, chat: ChatFn, cfg, source: str = "web",
                greedy: bool = False) -> None:
    prompts = [chat(PR.planner_messages(r.question, cfg.max_lines, source)) for r in rollouts]
    for r, p, text in zip(rollouts, prompts, generate(prompts, cfg.max_new_planner, greedy)):
        r.plan_prompt, r.plan_text = p, text
        set_plan(r, parse_plan(text, cfg.max_lines))


def set_plan(r: Rollout, lines: List[str]) -> None:
    """Install a plan. A reply without any numbered line falls back to one Worker on the whole question."""
    if not lines:
        lines = [PR.CONTROL_SUBTASK]
        r.meta["plan_fallback"] = True
    r.lines = list(lines)
    r.blocks = [Block(subtask=line) for line in lines]


def control_plan(r: Rollout, n_workers: int) -> None:
    """No-decomposition control: the same number of Workers, each sent after the original question."""
    set_plan(r, [PR.CONTROL_SUBTASK] * max(1, n_workers))
    r.meta["control"] = True


# ---- Workers -------------------------------------------------------------------------------------------------------
def run_workers(jobs: Sequence[Tuple[Rollout, int]], generate: GenerateFn, chat: ChatFn, tools, cfg,
                source: str = "web", greedy: bool = False) -> None:
    """Run Worker k of rollout r for every (r, k) in `jobs`, all in parallel, batching each step across Workers."""
    active = []
    for r, k in jobs:
        b = r.blocks[k]
        if b.pruned:
            continue
        b.messages = PR.worker_start_messages(r.question, b.subtask, cfg.worker_tool_calls, source)
        b.steps, b.shown, b.shown_ids, b.report, b.status = [], [], [], "", E.EMPTY
        active.append(b)
    for turn in range(cfg.worker_tool_calls + 1):
        if not active:
            break
        force = turn == cfg.worker_tool_calls
        if force:
            for b in active:
                b.messages[-1] = dict(b.messages[-1], content=b.messages[-1]["content"] + PR.FORCE_REPORT)
        prompts = [chat(b.messages) for b in active]
        texts = generate(prompts, cfg.max_new_report, greedy)
        searching, queries, opening, targets = [], [], [], []
        for b, p, text in zip(active, prompts, texts):
            report = parse_report(text)
            query = None if force else parse_tag(text, "search")
            target = None if force else parse_tag(text, "open")
            n = len(b.messages)
            if report is None and query is not None:
                b.steps.append(Step(n, p, text, "search"))
                searching.append(b)
                queries.append(query[:300])
            elif report is None and target is not None:
                b.steps.append(Step(n, p, text, "open"))
                opening.append(b)
                targets.append(target.strip("[] ")[:500])
            else:
                b.steps.append(Step(n, p, text, "report"))
                b.report = report if report is not None else (text or "").strip()[-1200:]
                b.status = E.check_report(b.report, b.shown)
            b.messages.append({"role": "assistant", "content": text})
        if queries:
            for b, hits in zip(searching, tools.search(queries, cfg.search_topk)):
                b.shown += [clip_words(h.get("text"), cfg.passage_words) for h in hits]
                b.shown += [h.get("title") or "" for h in hits]
                b.shown_ids += [str(h.get("docid", "")) for h in hits]
                b.messages.append({"role": "user",
                                   "content": "Search results:\n" + format_hits(hits, cfg.passage_words)})
        if targets:
            for b, target, page in zip(opening, targets, tools.open(targets, cfg.open_words)):
                text = clip_words(page, cfg.open_words) if page else ""
                if text:
                    b.shown.append(text)
                b.messages.append({"role": "user", "content": "Page [{}]:\n{}".format(
                    target, text or "(could not open this id; use an id from your search results)")})
        active = searching + opening


# ---- Aggregator ----------------------------------------------------------------------------------------------------
def aggregator_prompt(r: Rollout, chat: ChatFn, without: Optional[int] = None) -> str:
    return chat(PR.aggregator_messages(r.question, r.reports(without)))


def run_aggregator(rollouts: List[Rollout], generate: GenerateFn, chat: ChatFn, cfg, greedy: bool = False) -> None:
    prompts = [aggregator_prompt(r, chat) for r in rollouts]
    for r, p, text in zip(rollouts, prompts, generate(prompts, cfg.max_new_answer, greedy)):
        r.answer_prompt, r.answer_text = p, text


def run_team(rollouts: List[Rollout], generate: GenerateFn, chat: ChatFn, tools, cfg, source: str = "web",
             greedy: bool = False, worker_generate: Optional[GenerateFn] = None,
             worker_chat: Optional[ChatFn] = None) -> List[Rollout]:
    """Plan, execute and answer. `worker_generate` / `worker_chat` let a different model play the Workers and the
    Aggregator (used when only the Planner is swapped at evaluation)."""
    wg, wc = worker_generate or generate, worker_chat or chat
    run_planner(rollouts, generate, chat, cfg, source, greedy)
    run_workers([(r, k) for r in rollouts for k in range(len(r.blocks))], wg, wc, tools, cfg, source, greedy)
    run_aggregator(rollouts, wg, wc, cfg, greedy)
    return rollouts


# ---- reading contexts ----------------------------------------------------------------------------------------------
def step_read_contexts(question_lines: Sequence[str], k: int, block: Block, chat: ChatFn) -> List[str]:
    """Contexts of the readings taken before each step of `block`, as line k of the plan `question_lines`: the
    conversation the Worker had seen so far, followed by the read suffix (which carries the whole plan)."""
    suffix = PR.read_message(question_lines, k)
    return [chat(block.messages[:s.n_messages] + [suffix]) for s in block.steps]


def start_read_context(question: str, lines: Sequence[str], k: int, subtask: str, chat: ChatFn, cfg,
                       source: str = "web") -> str:
    """Context of the start reading: before any tool call. Equal to step_read_contexts(...)[0]."""
    return chat(PR.worker_start_messages(question, subtask, cfg.worker_tool_calls, source) + [PR.read_message(lines, k)])


def handoff_read_context(question: str, lines: Sequence[str], k: int, block: Block, chat: ChatFn, cfg,
                         source: str = "web") -> str:
    """Context of the reading after the hand-off: question, subtask and the report as handed in, then the read
    suffix. It is short on purpose, because it is re-read under every recombined plan."""
    final = block.steps[-1].completion if block.steps else ""
    msgs = PR.worker_start_messages(question, block.subtask, cfg.worker_tool_calls, source)
    return chat(msgs + [{"role": "assistant", "content": final}, PR.read_message(lines, k)])
