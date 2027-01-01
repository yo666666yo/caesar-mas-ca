"""Rounds of Planner -> parallel Workers -> frozen Aggregator, with every policy decision logged for credit assignment.

  Planner     reads the question and writes at most max_lines subtasks, one per numbered line, then stops. After every round it is
              shown, line by line, what came of its plan (the conclusion of each verified report) and the Aggregator's current
              answer, and replies DONE or with new subtasks, for at most cfg.rounds rounds. All of this is one conversation. A
              line that continues report r.k (round r, line k) ends with "(uses report r.k)"; the tag is removed before anybody
              else sees the line. It is only logged, no credit depends on it.
  Worker      one per line, in parallel, sees the question and its own line only, in every round. Each step it calls a tool
              (<search> or <open>) or hands in its <report>, which must quote its evidence word for word.
  Aggregator  a frozen model that always decodes greedily, so it adds no luck of its own. After every round it reads the
              question and every report so far that passed the evidence check and writes <answer>...</answer>. Its answer after
              the last round is the team's.

In training a trajectory may be split in two on its way (run_team, `rng`): both halves share the Round objects up to there, so
their Workers run once, and go on independently.

Every model call is a conversation (sequences.py): the Planner writes one reply per round, a Worker one per step, the Aggregator
one. What a model saw and wrote stays one token sequence.

This module has no torch dependency. A model is any object with
    chat(messages) -> str                               the opening prompt of a conversation
    encode(text) -> tokens, clip(text, n) -> str        clip: the first n tokens of a text
    template                                            the pieces of its chat template (sequences.Template)
    converse(chats, act, max_new, greedy)               goes on with every conversation, in place, until it is over; act(done)
                                                        receives the ones whose reply has just been finished, as (index,
                                                        conversation), and returns the next message of each, or None
and the tools are an object with `search(queries, k)` and `open(ids, words)`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from random import Random
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

from . import evidence as E
from . import prompts as PR
from .sequences import Conversation, Read, Reply, Sample

Ref = Tuple[int, int]           # (round, line) of a report, both counted from 0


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
    """One plan and its execution."""
    text: Reply                                         # what the Planner wrote
    lines: List[str] = field(default_factory=list)      # the subtasks, without their "(uses report r.k)" tags
    uses: List[Tuple[Ref, ...]] = field(default_factory=list)       # per line: the earlier reports it continues
    blocks: List[Block] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)


@dataclass
class Rollout:
    """One trajectory for one question. The two halves of a split trajectory hold the same Round objects up to the split."""
    qid: str
    question: str
    gold: str
    chat: Optional[Conversation] = None                 # the Planner's conversation: one reply per round, and DONE
    log: List[Dict] = field(default_factory=list)       # the same as messages
    rounds: List[Round] = field(default_factory=list)
    answers: List[str] = field(default_factory=list)    # what the Aggregator wrote after each round
    scores: List[float] = field(default_factory=list)   # its probability of the reference answer after each round (credit.py)
    ended: str = ""                                     # done | rounds (limit) | length (of the Planner's conversation)
    malformed: bool = False                             # ended by a reply that is neither DONE nor a plan
    split: Optional[int] = None                         # the decision (0: the plan of round 1) that was sampled twice

    @property
    def blocks(self) -> List[Block]:
        return [b for rd in self.rounds for b in rd.blocks]

    @property
    def decisions(self) -> int:
        """How often the Planner wrote."""
        return len(self.rounds) + (self.ended == "done")

    @property
    def answer_text(self) -> str:
        return self.answers[-1] if self.answers else ""

    def reports(self, rounds: Optional[int] = None, without: Collection[Ref] = ()) -> List[Tuple]:
        """(round, line, subtask, report) of the reports shown to the Aggregator, of all rounds or of the first `rounds`;
        `without`: the ones to leave out."""
        return [(t, k, b.subtask, b.report) for t, rd in enumerate(self.rounds[:rounds])
                for k, b in enumerate(rd.blocks) if b.visible and (t, k) not in without]

    def fork(self) -> "Rollout":
        return replace(self, chat=self.chat.fork(), log=list(self.log), rounds=list(self.rounds), answers=list(self.answers),
                       scores=list(self.scores))


class Role:
    """A model in one role. `max_new` overrides the generation limit the team asks for; `tokens` counts what it wrote."""

    def __init__(self, model, max_new: int = 0):
        self.model, self.max_new, self.tokens = model, max_new, 0
        self.thinks = getattr(model, "enable_thinking", False)

    def open(self, messages: List[Dict]) -> Conversation:
        return Conversation(list(self.model.encode(self.model.chat(messages))))

    def tell(self, chat: Conversation, message: str) -> None:
        """The next message of a conversation whose last reply is finished."""
        chat.ids += self.model.template.closing(chat.ids[-1]) + self.model.template.message(message)

    def converse(self, chats: List[Conversation], act: Callable, max_new: int, greedy: bool = False, items: Optional[List] = None) -> None:
        """items: the objects that act() writes to, one per conversation; with many GPUs they are exchanged (crew.py)."""
        if chats:
            before = sum(r.n_tokens for c in chats for r in c.replies)
            more = {"items": items} if items is not None and getattr(self.model, "exchanges", False) else {}
            self.model.converse(chats, act, self.max_new or max_new, greedy, **more)
            self.tokens += sum(r.n_tokens for c in chats for r in c.replies) - before

    def ask(self, chats: List[Conversation], max_new: int, greedy: bool = False) -> None:
        """One more reply in each conversation."""
        self.converse(chats, lambda done: [None] * len(done), max_new, greedy)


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


def split_uses(line: str, t: int) -> Tuple[str, List[Ref]]:
    """'Find X (uses report 1.2)' in the plan of round t -> ('Find X', [(0, 1)]): the subtask as everybody else sees it, and the
    reports it continues. A number without a round means the round before."""
    used = {(int(a) - 1, int(b) - 1) if b else (t - 1, int(a) - 1)
            for group in USES.findall(line) for a, b in re.findall(r"(\d+)(?:\.(\d+))?", group)}
    return " ".join(USES.sub(" ", line).split()), sorted(used)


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
def set_lines(rd: Round, lines: Sequence[str], uses: Optional[Sequence[Sequence[Ref]]] = None) -> None:
    rd.lines = list(lines)
    rd.uses = [tuple(u) for u in uses] if uses is not None else [()] * len(rd.lines)
    rd.blocks = [Block(subtask=line) for line in rd.lines]


def report_results(r: Rollout, planner: Role, cfg) -> None:
    """Tell the Planner what came of the last round. The work ends here if its conversation would get too long."""
    results = [(b.subtask, "not carried out" if b.pruned else b.status, b.report) for b in r.rounds[-1].blocks]
    message = PR.results_message(len(r.rounds) - 1, cfg.rounds, results, extract_answer(r.answers[-1]), cfg.finding_words)
    r.log.append({"role": "user", "content": message})
    if planner.thinks:              # thoughts are not kept, as in the template of these models (evaluation only)
        r.chat = planner.open(r.log)
        return
    before = len(r.chat.ids)
    planner.tell(r.chat, message)
    if len(r.chat.ids) + cfg.max_new_plan > cfg.max_plan_tokens:
        del r.chat.ids[before:]
        r.ended = "length"


def plan(rollouts: List[Rollout], t: int, planner: Role, cfg, source: str = "web", greedy: bool = False) -> None:
    """The Planner writes the plan of round t (counted from 0) of every trajectory, or ends the work. A reply without any numbered
    line counts as DONE; in the first round, where DONE is not possible, it falls back to one Worker on the whole question."""
    for r in rollouts:
        if t == 0:
            r.log = PR.planner_messages(r.question, cfg.max_lines, source, cfg.rounds)
            r.chat = planner.open(r.log)
        else:
            report_results(r, planner, cfg)
    rollouts = [r for r in rollouts if not r.ended]
    planner.ask([r.chat for r in rollouts], cfg.max_new_plan, greedy)
    for r in rollouts:
        text = r.chat.replies[-1]
        r.log.append({"role": "assistant", "content": strip_thinking(text)})
        shown = {(u, k) for u, rd in enumerate(r.rounds) for k, b in enumerate(rd.blocks) if b.visible}
        lines, uses, invalid = [], [], 0
        for raw in parse_plan(text, cfg.max_lines):
            subtask, used = split_uses(raw, t)
            if subtask:
                lines.append(subtask)
                uses.append(tuple(ref for ref in used if ref in shown))
                invalid += sum(ref not in shown for ref in used)        # no such report, or one the Planner never saw
        rd = Round(text)
        if not lines and t == 0:
            lines, uses, rd.meta["fallback"] = [PR.CONTROL_SUBTASK], [()], True
        if not lines:
            r.ended, r.malformed = "done", strip_thinking(text) != "DONE"
            continue
        set_lines(rd, lines, uses)
        rd.meta["invalid_uses"] = invalid
        r.rounds.append(rd)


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
    for question, b in todo:
        b.steps, b.shown, b.shown_ids, b.report, b.status = [], [], [], "", E.EMPTY
        b.forced = "" if cfg.worker_tool_calls else "calls"
        start = PR.worker_start_messages(question, b.subtask, cfg.worker_tool_calls, source)
        if b.forced:
            start[-1]["content"] += PR.FORCE_REPORT
        b.chat = worker.open(start)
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
                shown[i] = worker.model.clip(shown[i], cfg.max_shown_tokens) + (PR.FORCE_REPORT if b.forced else "")
            out.append(shown.get(i))
        return out

    worker.converse([b.chat for _, b in todo], act, cfg.max_new_report, greedy, items=[b for _, b in todo])


# ---- Aggregator ----------------------------------------------------------------------------------------------------
def run_aggregator(rollouts: List[Rollout], aggregator: Role, cfg) -> None:
    """The team's answer after the round that has just been carried out. A round without a new verified report changes nothing."""
    asked = [r for r in rollouts if not r.answers or any(b.visible for b in r.rounds[-1].blocks)]
    chats = [aggregator.open(PR.aggregator_messages(r.question, r.reports())) for r in asked]
    aggregator.ask(chats, cfg.max_new_answer, True)
    new = {id(r): str(chat.replies[0]) for r, chat in zip(asked, chats)}
    for r in rollouts:
        r.answers.append(new.get(id(r), r.answer_text))


# ---- the whole protocol ----------------------------------------------------------------------------------------------
def run_team(starts: List[Rollout], team: Team, tools, cfg, source: str = "web", greedy: bool = False,
             rng: Optional[Random] = None, on_plan: Optional[Callable[[List[Rollout], int], None]] = None) -> List[List[Rollout]]:
    """Plan, execute and answer, round by round, until the Planner is done. Returns the trajectories that came of every start:
    one, or two if it was split.

    rng: the coins of the splits (training). Before each decision from round 2 on, a trajectory that has not been split yet is
    split with probability cfg.split_prob, and surely before the last decision there can be: its plan is then sampled twice, and
    both halves go on independently. The coin is thrown before the decision, so what is compared does not depend on it.
    on_plan(rollouts, t) is called after the Planner has written round t and before any Worker runs (pruning and the
    no-decomposition control change the plans there)."""
    families = [[r] for r in starts]
    for t in range(cfg.rounds):
        if t and rng is not None and cfg.split_prob > 0:
            for family in families:
                if len(family) == 1 and not family[0].ended and (t == cfg.rounds - 1 or rng.random() < cfg.split_prob):
                    family[0].split = t
                    family.append(family[0].fork())
        live = [r for family in families for r in family if not r.ended]
        if not live:
            break
        plan(live, t, team.planner, cfg, source, greedy)
        live = [r for r in live if not r.ended]
        if on_plan and live:
            on_plan(live, t)
        run_workers([(r.question, b) for r in live for b in r.rounds[t].blocks], team.worker, tools, cfg, source, greedy)
        run_aggregator(live, team.aggregator, cfg)
        if t == cfg.rounds - 1:
            for r in live:
                r.ended = "rounds"
    return families


# ---- readings ------------------------------------------------------------------------------------------------------
# `worker` is the model of the Workers.
def plan_question(r: Rollout, t: int, k: int, worker, handed_in: bool = False) -> List[int]:
    """The message that asks the Worker of line k of round t what its report will contribute. It carries the plan of the round and
    the answer the team had before it; once the report has been handed in, also that it was discarded, if it was."""
    answer = extract_answer(r.answers[t - 1]) if t else None
    status = r.rounds[t].blocks[k].status if handed_in else E.VERIFIED
    return worker.template.message(PR.read_message(t, r.rounds[t].lines, k, answer, status))


def before_reply(reply: Reply, worker) -> int:
    """How much of a conversation comes before a reply, without the generation prompt: a reading branches off here."""
    return reply.start - len(worker.template.generation)


def step_reads(block: Block, question: List[int], worker) -> List[Read]:
    """The readings before each step, along the Worker's conversation. question: from plan_question."""
    return [Read(before_reply(s.completion, worker), question) for s in block.steps]


def alone_read(block: Block, worker) -> Read:
    """The reading, before the first step, that predicts what the report of this subtask will be worth on its own."""
    return Read(before_reply(block.steps[0].completion, worker), worker.template.message(PR.READ_ALONE))


def handoff_sample(block: Block, question: List[int], worker) -> Sample:
    """The reading after the hand-off sees the question, the subtask and the report as handed in. The search history is left
    out; what the report is worth depends on the report."""
    ids, final = block.chat.ids, block.steps[-1].completion
    short = ids[:block.steps[0].completion.start] + ids[final.start:final.end]
    short = short + worker.template.closing(short[-1])
    return Sample("worker", short, reads=[Read(len(short), question)])


def start_sample(r: Rollout, t: int, k: int, worker, cfg, source: str = "web") -> Sample:
    """The reading of alone_read for a Worker that has not run."""
    ids = worker.encode(worker.chat(PR.worker_start_messages(r.question, r.rounds[t].lines[k], cfg.worker_tool_calls, source)))
    ids = ids[:len(ids) - len(worker.template.generation)]
    return Sample("worker", ids, reads=[Read(len(ids), worker.template.message(PR.READ_ALONE))])
