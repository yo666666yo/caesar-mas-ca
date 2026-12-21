"""One or two rounds of Planner -> parallel Workers, answered by a frozen Aggregator, with every policy decision logged for
credit assignment.

  Planner     round 1: reads the question and writes at most max_lines subtasks, one per numbered line, then stops.
              round 2: is shown the verified reports and the Aggregator's current answer, and replies DONE or with at most
              max_lines new subtasks. A line that continues report N ends with "(uses report N)"; the tag is removed before
              anybody else sees the line and only matters for the credit of the Worker behind report N.
  Worker      one per line, in parallel, sees the question and its own line only, in both rounds. Each step it calls a tool
              (<search> or <open>) or hands in its <report>, which must quote its evidence word for word.
  Aggregator  a frozen model that always decodes greedily, so it adds no luck of its own. It reads the question and every
              report so far that passed the evidence check and writes <answer>...</answer>.

In training the first round of every plan is continued several times (run_team, `branches`): the continuations share the
first Round object, so its Workers run once and its reports are the same in all of them.

This module has no torch dependency: a model is any object with `generate(prompts, max_new, greedy)` and `chat(messages)`,
and the tools are an object with `search(queries, k)` and `open(ids, words)`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

from . import evidence as E
from . import prompts as PR
from .generation import Generated, sampled_tokens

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
    alone: float = 0.0              # S_k: the team score when the Aggregator reads this report and nothing else
    expected: float = 0.0           # E_k: what the Worker's model expects S_k to be before the Worker starts (raw reading)
    advantages: List[float] = field(default_factory=list)

    @property
    def visible(self) -> bool:
        """True when the report is shown to the Aggregator (and, after the first round, to the Planner)."""
        return self.status == E.VERIFIED and not self.pruned

    @property
    def tool_calls(self) -> int:
        return sum(1 for s in self.steps if s.kind != "report")


@dataclass
class Round:
    """One reply of the Planner and the execution of its lines."""
    prompt: str = ""
    text: str = ""                                      # what the Planner generated, with its sampled tokens (Generated)
    lines: List[str] = field(default_factory=list)      # the subtasks, without their "(uses report N)" tags
    uses: List[Tuple[int, ...]] = field(default_factory=list)   # per line: the first-round lines whose reports it continues
    blocks: List[Block] = field(default_factory=list)
    done: bool = False                                  # second round: nobody was sent out again
    meta: Dict = field(default_factory=dict)


@dataclass
class Rollout:
    """One trajectory for one question. Continuations of the same first round hold the same Round object in rounds[0]."""
    qid: str
    question: str
    gold: str
    rounds: List[Round] = field(default_factory=list)
    first_answer: str = ""          # the Aggregator's answer after the first round
    answer_text: str = ""           # ... and at the end
    first_score: float = 0.0        # its probability of the reference answer after the first round
    score: float = 0.0              # ... and at the end: the team score
    meta: Dict = field(default_factory=dict)

    @property
    def blocks(self) -> List[Block]:
        return [b for rd in self.rounds for b in rd.blocks]

    def reports(self, rounds: Optional[int] = None, without: Collection[Tuple[int, int]] = ()) -> List[Tuple]:
        """(round, line, subtask, report) of the reports shown to the Aggregator, of all rounds or of the first `rounds`;
        `without`: (round, line) pairs to leave out."""
        return [(t, k, b.subtask, b.report) for t, rd in enumerate(self.rounds[:rounds])
                for k, b in enumerate(rd.blocks) if b.visible and (t, k) not in without]

    def fork(self, n: int) -> List["Rollout"]:
        return [replace(self, rounds=list(self.rounds), meta=dict(self.meta)) for _ in range(n)]


class Role:
    """A model in one role. `max_new` overrides the generation limit the team asks for; `tokens` counts what it wrote."""

    def __init__(self, model, max_new: int = 0):
        self.model, self.max_new, self.tokens = model, max_new, 0

    def chat(self, messages: List[Dict]) -> str:
        return self.model.chat(messages)

    def generate(self, prompts: List[str], max_new: int, greedy: bool = False) -> List[Generated]:
        out = self.model.generate(prompts, self.max_new or max_new, greedy) if prompts else []
        self.tokens += sum(len(sampled_tokens(g)) for g in out)
        return out


@dataclass
class Team:
    planner: Role
    worker: Role
    aggregator: Role


# ---- parsing ------------------------------------------------------------------------------------------------------
USES = re.compile(r"\(\s*uses?\s+reports?\b([^()]*)\)", re.I)


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?(?:</think>|$)", "", text or "", flags=re.S).strip()


def parse_plan(text: str, max_lines: int) -> List[str]:
    lines = []
    for raw in strip_thinking(text).splitlines():
        m = re.match(r"^\s*\d+\s*[.)]\s*(.+?)\s*$", raw)
        if m:
            lines.append(" ".join(m.group(1).split()))
    return lines[:max_lines]


def split_uses(line: str) -> Tuple[str, List[int]]:
    """'Find X (uses report 2)' -> ('Find X', [1]): the subtask as everybody else sees it, and the lines it continues."""
    used = sorted({int(n) - 1 for group in USES.findall(line) for n in re.findall(r"\d+", group)})
    return " ".join(USES.sub(" ", line).split()), used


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
def set_lines(rd: Round, lines: Sequence[str], uses: Optional[Sequence[Sequence[int]]] = None) -> None:
    rd.lines = list(lines)
    rd.uses = [tuple(u) for u in uses] if uses is not None else [()] * len(rd.lines)
    rd.blocks = [Block(subtask=line) for line in rd.lines]


def plan_first(rollouts: List[Rollout], planner: Role, cfg, source: str = "web", greedy: bool = False) -> None:
    """A reply without any numbered line falls back to one Worker on the whole question."""
    prompts = [planner.chat(PR.planner_messages(r.question, cfg.max_lines, source, cfg.rounds)) for r in rollouts]
    for r, p, text in zip(rollouts, prompts, planner.generate(prompts, cfg.max_new_planner, greedy)):
        rd = Round(p, text)
        lines = parse_plan(text, cfg.max_lines)
        if not lines:
            lines, rd.meta["fallback"] = [PR.CONTROL_SUBTASK], True
        set_lines(rd, lines)
        r.rounds = [rd]


def plan_second(rollouts: List[Rollout], planner: Role, cfg, source: str = "web", greedy: bool = False) -> None:
    """DONE ends the work; so does a reply without any numbered line (counted as malformed)."""
    prompts = []
    for r in rollouts:
        first = r.rounds[0]
        results = [(b.subtask, "not carried out" if b.pruned else b.status, b.report) for b in first.blocks]
        prompts.append(planner.chat(PR.second_round_messages(r.question, strip_thinking(first.text), results,
                                                             extract_answer(r.first_answer), cfg.max_lines, source)))
    for r, p, text in zip(rollouts, prompts, planner.generate(prompts, cfg.max_new_second_plan, greedy)):
        rd = Round(p, text)
        shown = {k for k, b in enumerate(r.rounds[0].blocks) if b.visible}
        lines, uses, invalid = [], [], 0
        for raw in parse_plan(text, cfg.max_lines):
            subtask, used = split_uses(raw)
            if subtask:
                lines.append(subtask)
                uses.append(tuple(k for k in used if k in shown))
                invalid += sum(k not in shown for k in used)        # no such report, or one the Planner never saw
        set_lines(rd, lines, uses)
        rd.done = not lines
        rd.meta.update(invalid_uses=invalid, malformed=rd.done and strip_thinking(text) != "DONE")
        r.rounds = r.rounds[:1] + [rd]


def control_round(rd: Round) -> None:
    """No-decomposition control: as many Workers as the Planner asked for, each sent after the original question."""
    rd.meta["control"] = True
    set_lines(rd, [PR.CONTROL_SUBTASK] * len(rd.lines))


# ---- Workers -------------------------------------------------------------------------------------------------------
def run_workers(jobs: Sequence[Tuple[str, Block]], worker: Role, tools, cfg, source: str = "web",
                greedy: bool = False) -> None:
    """Run the Worker of every (question, block), all in parallel, batching each step across Workers."""
    active = []
    for question, b in jobs:
        if b.pruned:
            continue
        b.messages = PR.worker_start_messages(question, b.subtask, cfg.worker_tool_calls, source)
        b.steps, b.shown, b.shown_ids, b.report, b.status = [], [], [], "", E.EMPTY
        active.append(b)
    for turn in range(cfg.worker_tool_calls + 1):
        if not active:
            break
        force = turn == cfg.worker_tool_calls
        if force:
            for b in active:
                b.messages[-1] = dict(b.messages[-1], content=b.messages[-1]["content"] + PR.FORCE_REPORT)
        prompts = [worker.chat(b.messages) for b in active]
        texts = worker.generate(prompts, cfg.max_new_report, greedy)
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
def run_aggregator(rollouts: List[Rollout], aggregator: Role, cfg) -> None:
    prompts = [aggregator.chat(PR.aggregator_messages(r.question, r.reports())) for r in rollouts]
    for r, text in zip(rollouts, aggregator.generate(prompts, cfg.max_new_answer, True)):
        r.answer_text = text


# ---- the whole protocol ----------------------------------------------------------------------------------------------
def run_team(starts: List[Rollout], team: Team, tools, cfg, source: str = "web", greedy: bool = False, branches: int = 1,
             on_plan: Optional[Callable[[List[Rollout], int], None]] = None) -> List[List[Rollout]]:
    """Plan, execute and answer, in one or two rounds (cfg.rounds). Returns the continuations of every start: `branches`
    trajectories that share the first round, or the start itself when there is only one round.

    on_plan(rollouts, t) is called after the Planner has written round t and before any Worker runs (pruning and the
    no-decomposition control change the plans there)."""
    def execute(rollouts: List[Rollout], t: int) -> None:
        if on_plan:
            on_plan(rollouts, t)
        run_workers([(r.question, b) for r in rollouts for b in r.rounds[t].blocks], team.worker, tools, cfg, source, greedy)

    plan_first(starts, team.planner, cfg, source, greedy)
    execute(starts, 0)
    run_aggregator(starts, team.aggregator, cfg)
    for r in starts:
        r.first_answer = r.answer_text
    if cfg.rounds == 1:
        return [[r] for r in starts]
    families = [r.fork(branches) for r in starts]
    rollouts = [r for family in families for r in family]
    plan_second(rollouts, team.planner, cfg, source, greedy)
    execute(rollouts, 1)
    run_aggregator([r for r in rollouts if not r.rounds[1].done], team.aggregator, cfg)     # DONE keeps the first answer
    return families


# ---- reading contexts ----------------------------------------------------------------------------------------------
def step_read_contexts(plans: Sequence[Sequence[str]], k: int, block: Block, chat: ChatFn) -> List[str]:
    """Contexts of the readings taken before each step of `block`, line k of plans[-1]: the conversation the Worker had
    seen so far, followed by the read message (which carries the plans)."""
    suffix = PR.read_message(plans, k)
    return [chat(block.messages[:s.n_messages] + [suffix]) for s in block.steps]


def start_read_context(question: str, plans: Sequence[Sequence[str]], k: int, chat: ChatFn, cfg, source: str = "web") -> str:
    """Context of the start reading: before any tool call. Equal to step_read_contexts(...)[0]."""
    return chat(PR.worker_start_messages(question, plans[-1][k], cfg.worker_tool_calls, source) + [PR.read_message(plans, k)])


def alone_read_context(question: str, subtask: str, chat: ChatFn, cfg, source: str = "web") -> str:
    """Context of the reading that predicts what the report of this subtask will be worth on its own."""
    return chat(PR.worker_start_messages(question, subtask, cfg.worker_tool_calls, source)
                + [{"role": "user", "content": PR.READ_ALONE}])


def handoff_read_context(question: str, plans: Sequence[Sequence[str]], k: int, block: Block, chat: ChatFn, cfg,
                         source: str = "web") -> str:
    """Context of the reading after the hand-off: question, subtask and the report as handed in, then the read message.
    The search history is left out; what the report is worth depends on the report."""
    final = block.steps[-1].completion if block.steps else ""
    msgs = PR.worker_start_messages(question, block.subtask, cfg.worker_tool_calls, source)
    return chat(msgs + [{"role": "assistant", "content": final}, PR.read_message(plans, k)])
