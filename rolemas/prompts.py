"""Prompts of the three roles and of the credit reading; a role is its prompt.

The Worker never sees the other lines of a plan or a report of another Worker, in either round: its prompts contain the
question and its own subtask only. What a second-round Worker has to know from the first round is therefore written into
its subtask by the Planner. The reading does see the plans, through a user message (read_message) that is appended to the
Worker's context for the reading only and never becomes part of the context an action is generated from.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from . import evidence as E

PLANNER_SYSTEM = (
    "You lead a research team that answers a hard question by searching {source}. Split the question into at most "
    "{max_lines} subtasks. Each subtask goes to one worker. A worker sees only the original question and its own "
    "subtask and works in parallel with the others, so every subtask must make sense on its own and say what to "
    "look for. Write one subtask per line, numbered '1. ', '2. ', and so on, and write nothing else. Use fewer "
    "lines when fewer are enough. Do not answer the question."
)

# appended to PLANNER_SYSTEM, in both rounds, when the team may work in two rounds
SECOND_ROUND = (
    "\n\nThe team works in at most two rounds. After the first round you are shown the reports and the team's current "
    "answer. Check whether every condition of the question is settled by a quoted piece of evidence. Reply with exactly "
    "DONE if nothing is missing or if another round would not help. Otherwise write at most {max_lines} new subtasks in "
    "the same format, only for what is still missing. The new workers cannot see any report, so write every known fact "
    "they need into the subtask itself. When a subtask continues report N, end its line with (uses report N)."
)

WORKER_SYSTEM = (
    "You are a worker in a research team. You are given the team's question and ONE subtask; other workers handle "
    "other subtasks and you cannot see them. Find evidence for your subtask by searching {source}.\n"
    "Reply with exactly one tag per turn:\n"
    "<search>keywords</search> runs a search and returns the top results.\n"
    "<open>id</open> opens one of the results you were shown (use the id in square brackets) and returns more of "
    "its text.\n"
    "You may use these tools at most {tool_calls} times in total. When you are done, hand in your report:\n"
    "<report>\n"
    "Finding: what you established for your subtask, or 'nothing found'.\n"
    "Evidence: \"a sentence copied word for word from a result you were shown\" [its id]\n"
    "Candidate answer: your answer to the team's question if your finding settles it, otherwise 'unknown'\n"
    "</report>\n"
    "Give one Evidence line per quote. A quote must be copied exactly from the results; a report with a quote "
    "that does not appear in them is discarded, and so is a report without any quote."
)

AGGREGATOR_SYSTEM = (
    "You write the team's final answer. You are given the question and the reports whose quoted evidence was "
    "verified. Weigh the evidence and reply with only <answer>the final answer, a few words</answer>. Always give "
    "your best guess, even when the reports are incomplete."
)

FORCE_REPORT = "\n\nNo tool calls left. Hand in your <report> now."

READ_FIRST = (
    "[Reading] The team's whole plan for this question is:\n{plan}\n"
    "You are working on line {line}. Estimate how much your final report will contribute to the team's answer."
)
READ_SECOND = (
    "[Reading] The team's first plan for this question was:\n{first}\n"
    "Its reports have come in, and the team now works on a second plan:\n{plan}\n"
    "You are working on line {line} of the second plan. Estimate how much your final report will contribute to the "
    "team's answer."
)

# A second reading, taken once before a Worker starts and only used to take the Workers' luck out of the Planner's score. What
# it predicts depends on nothing but the question and the subtask, so it does not mention the plan.
READ_ALONE = (
    "[Reading] Suppose the team answers the question from your final report alone, without any other report. Estimate how "
    "likely its answer is to be correct."
)

# what the Planner is told about a first-round report that is not shown to it
NOT_SHOWN = {E.FABRICATED: "discarded, because a quote in it does not occur in what the worker was shown",
             E.UNSUPPORTED: "discarded, because it quotes no evidence",
             E.EMPTY: "no report"}

CONTROL_SUBTASK = "Answer the original question directly: find the evidence that settles it."

SOURCES = {"web": "the web", "corpus": "a fixed document collection"}


def render_plan(lines: Sequence[str]) -> str:
    return "\n".join("{}. {}".format(i + 1, line) for i, line in enumerate(lines))


def planner_messages(question: str, max_lines: int, source: str = "web", rounds: int = 2) -> List[Dict]:
    """First round. With two rounds the Planner knows from the start that it may send out a second one, so it can begin
    with what the rest depends on."""
    system = PLANNER_SYSTEM + (SECOND_ROUND if rounds > 1 else "")
    return [{"role": "system", "content": system.format(source=SOURCES[source], max_lines=max_lines)},
            {"role": "user", "content": "Question:\n" + question}]


def second_round_messages(question: str, first_plan: str, results: Sequence[Tuple[str, str, str]], answer: Optional[str],
                          max_lines: int, source: str = "web") -> List[Dict]:
    """The same conversation goes on: what the Planner wrote in the first round, then what came of it. results:
    (subtask, status, report) of every first-round line. The text of a report is shown only when it passed the evidence
    check, and the search behind it never is. answer: what the Aggregator answers from the first round."""
    parts = []
    for k, (subtask, status, report) in enumerate(results):
        head = "Report {} (subtask: {}):".format(k + 1, subtask)
        parts.append(head + "\n" + report if status == E.VERIFIED else head + " " + NOT_SHOWN.get(status, status))
    body = ("The first round is over.\n\n{}\n\nThe team's current answer: {}\n\nReply with exactly DONE, or with the "
            "subtasks of the second round.".format("\n\n".join(parts), answer or "(none)"))
    return planner_messages(question, max_lines, source) + [{"role": "assistant", "content": first_plan},
                                                            {"role": "user", "content": body}]


def worker_start_messages(question: str, subtask: str, tool_calls: int, source: str = "web") -> List[Dict]:
    return [{"role": "system", "content": WORKER_SYSTEM.format(source=SOURCES[source], tool_calls=tool_calls)},
            {"role": "user", "content": "Question:\n{}\n\nYour subtask:\n{}".format(question, subtask)}]


def read_message(plans: Sequence[Sequence[str]], line_index: int) -> Dict:
    """plans: the plans up to and including the one the Worker works on (one in the first round, two in the second)."""
    if len(plans) == 1:
        text = READ_FIRST.format(plan=render_plan(plans[0]), line=line_index + 1)
    else:
        text = READ_SECOND.format(first=render_plan(plans[0]), plan=render_plan(plans[1]), line=line_index + 1)
    return {"role": "user", "content": text}


def aggregator_messages(question: str, reports: Sequence[tuple]) -> List[Dict]:
    """reports: (round, line, subtask, report text) of the verified reports only. Reports keep the numbers of their round
    and line, so removing one report does not change the text of the others."""
    if reports:
        body = "\n\n".join("Report of round {}, line {} (subtask: {}):\n{}".format(t + 1, k + 1, subtask, text)
                           for t, k, subtask, text in reports)
    else:
        body = "(no verified reports)"
    return [{"role": "system", "content": AGGREGATOR_SYSTEM},
            {"role": "user", "content": "Question:\n{}\n\n{}".format(question, body)}]


def answer_completion(gold: str) -> str:
    """The Aggregator reply whose probability is the team score."""
    return "<answer>{}</answer>".format((gold or "").strip())
