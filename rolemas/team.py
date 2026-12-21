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

Every model call is a conversation (sequences.py): a Planner or an Aggregator writes one reply to its prompt, a Worker writes
one reply per step and is shown the result of each tool call in between. Its whole conversation stays one token sequence.

This module has no torch dependency. A model is any object with
    chat(messages) -> str                               the opening prompt of a conversation
    converse(prompts, act, max_new, greedy)             writes every conversation to its end; act(done) receives the
                                                        conversations whose reply has just been finished, as (index,
                                                        conversation), and returns the next message of each, or None
    clip(text, n) -> str                                the first n tokens of a text
and the tools are an object with `search(queries, k)` and `open(ids, words)`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

from . import evidence as E
from . import prompts as PR
from .sequences import Conversation, Read, Reply, Sample


# ---- data ---------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    """One Worker turn."""
    completion: Reply
    kind: str                       # search | open | report


@dataclass
class Block:
    """One line of a plan together with its execution."""
    subtask: str
    chat: Optional[Conversation] = None                 # the Worker's whole conversation
    steps: List[Step] = field(default_factory=list)
    forced: str = ""                                    # why it had to hand in its report: calls | length | "" (it chose to)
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
    chat: Optional[Conversation] = None                 # the Planner's prompt and its reply
    lines: List[str] = field(default_factory=list)      # the subtasks, without their "(uses report N)" tags
    uses: List[Tuple[int, ...]] = field(default_factory=list)   # per line: the first-round lines whose reports it continues
    blocks: List[Block] = field(default_factory=list)
    done: bool = False                                  # second round: nobody was sent out again
    meta: Dict = field(default_factory=dict)

    @property
    def text(self) -> Reply:
        """What the Planner wrote."""
        return self.chat.replies[0]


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

    def clip(self, text: str, n: int) -> str:
        return self.model.clip(text, n)

    def converse(self, prompts: List[str], act: Callable, max_new: int, greedy: bool = False) -> List[Conversation]:
        chats = self.model.converse(prompts, act, self.max_new or max_new, greedy) if prompts else []
        self.tokens += sum(r.n_tokens for c in chats for r in c.replies)
        return chats

    def ask(self, prompts: List[str], max_new: int, greedy: bool = False) -> List[Conversation]:
        """One reply to each prompt."""
        return self.converse(prompts, lambda done: [None] * len(done), max_new, greedy)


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
    for r, chat in zip(rollouts, planner.ask(prompts, cfg.max_new_planner, greedy)):
        rd = Round(chat)
        lines = parse_plan(rd.text, cfg.max_lines)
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
    for r, chat in zip(rollouts, planner.ask(prompts, cfg.max_new_second_plan, greedy)):
        rd = Round(chat)
        shown = {k for k, b in enumerate(r.rounds[0].blocks) if b.visible}
        lines, uses, invalid = [], [], 0
        for raw in parse_plan(rd.text, cfg.max_lines):
            subtask, used = split_uses(raw)
            if subtask:
                lines.append(subtask)
                uses.append(tuple(k for k in used if k in shown))
                invalid += sum(k not in shown for k in used)        # no such report, or one the Planner never saw
        set_lines(rd, lines, uses)
        rd.done = not lines
        rd.meta.update(invalid_uses=invalid, malformed=rd.done and strip_thinking(rd.text) != "DONE")
        r.rounds = r.rounds[:1] + [rd]


def control_round(rd: Round) -> None:
    """No-decomposition control: as many Workers as the Planner asked for, each sent after the original question."""
    rd.meta["control"] = True
    set_lines(rd, [PR.CONTROL_SUBTASK] * len(rd.lines))


# ---- Workers -------------------------------------------------------------------------------------------------------
def run_workers(jobs: Sequence[Tuple[str, Block]], worker: Role, tools, cfg, source: str = "web",
                greedy: bool = False) -> None:
    """Run the Worker of every (question, block), all in parallel. A Worker makes at most cfg.worker_tool_calls tool calls. It
    is also asked for its report when another call could make its conversation longer than cfg.max_seq_tokens, so every
    conversation can be trained on as a whole."""
    todo = [(q, b) for q, b in jobs if not b.pruned]
    prompts = []
    for question, b in todo:
        b.steps, b.shown, b.shown_ids, b.report, b.status = [], [], [], "", E.EMPTY
        b.forced = "" if cfg.worker_tool_calls else "calls"
        start = PR.worker_start_messages(question, b.subtask, cfg.worker_tool_calls, source)
        if b.forced:
            start[-1]["content"] += PR.FORCE_REPORT
        prompts.append(worker.chat(start))
    step = cfg.max_new_report + cfg.max_shown_tokens + 32       # the most a step can add: the reply, what it is shown, the frame

    def act(done: List[Tuple[int, Conversation]]) -> List[Optional[str]]:
        shown: Dict[int, str] = {}
        searches, opens = [], []
        for i, chat in done:
            b, reply = todo[i][1], chat.replies[-1]
            report = parse_report(reply)
            query = parse_tag(reply, "search") if report is None and not b.forced else None
            target = parse_tag(reply, "open") if report is None and not b.forced and query is None else None
            if query is not None:
                b.steps.append(Step(reply, "search"))
                searches.append((i, query[:300]))
            elif target is not None:
                b.steps.append(Step(reply, "open"))
                opens.append((i, target.strip("[] ")[:500]))
            else:
                b.steps.append(Step(reply, "report"))
                b.report = report if report is not None else reply.strip()[-1200:]
                b.status = E.check_report(b.report, b.shown)
        for (i, _), hits in zip(searches, tools.search([q for _, q in searches], cfg.search_topk) if searches else []):
            b = todo[i][1]
            b.shown += [clip_words(h.get("text"), cfg.passage_words) for h in hits]
            b.shown += [h.get("title") or "" for h in hits]
            b.shown_ids += [str(h.get("docid", "")) for h in hits]
            shown[i] = "Search results:\n" + format_hits(hits, cfg.passage_words)
        for (i, target), page in zip(opens, tools.open([t for _, t in opens], cfg.open_words) if opens else []):
            text = clip_words(page, cfg.open_words) if page else ""
            if text:
                todo[i][1].shown.append(text)
            shown[i] = "Page [{}]:\n{}".format(target, text or "(could not open this id; use an id from your search results)")
        out = []
        for i, chat in done:
            b = todo[i][1]
            if i in shown:
                if b.tool_calls >= cfg.worker_tool_calls:
                    b.forced = "calls"
                elif len(chat.ids) + 2 * step > cfg.max_seq_tokens:
                    b.forced = "length"
                shown[i] = worker.clip(shown[i], cfg.max_shown_tokens) + (PR.FORCE_REPORT if b.forced else "")
            out.append(shown.get(i))
        return out

    for (_, b), chat in zip(todo, worker.converse(prompts, act, cfg.max_new_report, greedy)):
        b.chat = chat


# ---- Aggregator ----------------------------------------------------------------------------------------------------
def run_aggregator(rollouts: List[Rollout], aggregator: Role, cfg) -> None:
    prompts = [aggregator.chat(PR.aggregator_messages(r.question, r.reports())) for r in rollouts]
    for r, chat in zip(rollouts, aggregator.ask(prompts, cfg.max_new_answer, True)):
        r.answer_text = str(chat.replies[0])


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


# ---- readings ------------------------------------------------------------------------------------------------------
# `worker` is the model of the Workers; it also has
#     encode(text) -> tokens
#     template                the pieces of its chat template (sequences.Template)
def plan_question(plans: Sequence[Sequence[str]], k: int, worker) -> List[int]:
    """The message that asks the Worker of line k of plans[-1] what its report will contribute. It carries the plans."""
    return worker.template.message(PR.read_message(plans, k)["content"])


def before_reply(reply: Reply, worker) -> int:
    """How much of a conversation comes before a reply, without the generation prompt: a reading branches off here."""
    return reply.start - len(worker.template.generation)


def step_reads(block: Block, plans: Sequence[Sequence[str]], k: int, worker) -> List[Read]:
    """The readings before each step, along the Worker's conversation."""
    question = plan_question(plans, k, worker)
    return [Read(before_reply(s.completion, worker), question) for s in block.steps]


def alone_read(block: Block, worker) -> Read:
    """The reading, before the first step, that predicts what the report of this subtask will be worth on its own."""
    return Read(before_reply(block.steps[0].completion, worker), worker.template.message(PR.READ_ALONE))


def handoff_sample(block: Block, plans: Sequence[Sequence[str]], k: int, worker) -> Sample:
    """The reading after the hand-off sees the question, the subtask and the report as handed in. The search history is left
    out; what the report is worth depends on the report."""
    ids, final = block.chat.ids, block.steps[-1].completion
    short = ids[:block.steps[0].completion.start] + ids[final.start:final.end]
    short = short + worker.template.closing(short[-1])
    return Sample("worker", short, reads=[Read(len(short), plan_question(plans, k, worker))])


def start_sample(question: str, plans: Sequence[Sequence[str]], k: int, worker, cfg, source: str = "web") -> Sample:
    """The start reading of a Worker that has not run: the first of step_reads."""
    ids = worker.encode(worker.chat(PR.worker_start_messages(question, plans[-1][k], cfg.worker_tool_calls, source)))
    ids = ids[:len(ids) - len(worker.template.generation)]
    return Sample("worker", ids, reads=[Read(len(ids), plan_question(plans, k, worker))])
