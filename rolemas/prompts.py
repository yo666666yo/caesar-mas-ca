"""Prompts of the three roles and of the credit reading; a role is its prompt.

The Worker never sees the other lines of a plan or a report of another Worker, in any round: its prompts contain the question
and its own subtask only. What it has to know from earlier rounds is therefore written into its subtask by the Planner. The
reading does see the plan, through a user message (read_message) that is appended to the Worker's context for the reading only
and never becomes part of the context an action is generated from.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from . import evidence as E

PLANNER_SYSTEM = (
    "You lead a research team that answers a hard question by searching {source}. Split the question into at most "
    "{max_lines} subtasks. Each subtask goes to one worker. A worker sees only the original question and its own "
    "subtask and works in parallel with the others, so every subtask must make sense on its own and say what to "
    "look for. Write one subtask per line, numbered '1. ', '2. ', and so on, and write nothing else. Use fewer "
    "lines when fewer are enough. Do not answer the question."
)

# appended to PLANNER_SYSTEM when the team may work in more than one round
MORE_ROUNDS = (
    "\n\nThe team works in rounds, at most {rounds}. After every round you are shown what each worker found and the team's "
    "current answer. Check whether every condition of the question is settled. Reply with exactly DONE if nothing is missing "
    "or if another round would not help. Otherwise write at most {max_lines} new subtasks in the same format, only for what "
    "is still missing. Use no more rounds than you need. The new workers cannot see any report, so write every known fact "
    "they need into the subtask itself. When a subtask continues report 2.1 (round 2, line 1), end its line with (uses "
    "report 2.1)."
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
    "[Reading] The team's plan for the first round is:\n{plan}\n"
    "You are working on line {line}. Estimate how much better the team's final result will be than if the team stopped right "
    "after this round without your report."
)
READ_LATER = (
    "[Reading] The team is in round {round}. Its answer so far is: {answer}\nThe plan for this round is:\n{plan}\n"
    "You are working on line {line}. Estimate how much better the team's final result will be than if the team stopped right "
    "after this round without your report."
)
# added after the hand-off when the report did not pass the evidence check: the later rounds then go on without it
READ_NOT_SHOWN = "\nThe team does not get to see your report: {}."

# A second reading, taken once before a Worker starts and only used to take the Workers' luck out of the Planner's score. What
# it predicts depends on nothing but the question and the subtask, so it does not mention the plan.
READ_ALONE = (
    "[Reading] Suppose the team answers the question from your final report alone, without any other report. Estimate how "
    "likely its answer is to be correct."
)

# what the Planner is told about a line without a report that passed the check
NOT_SHOWN = {E.FABRICATED: "discarded, because a quote in it does not occur in what the worker was shown",
             E.UNSUPPORTED: "discarded, because it quotes no evidence",
             E.EMPTY: "no report"}

CONTROL_SUBTASK = "Answer the original question directly: find the evidence that settles it."

SOURCES = {"web": "the web", "corpus": "a fixed document collection"}


def render_plan(lines: Sequence[str]) -> str:
    return "\n".join("{}. {}".format(i + 1, line) for i, line in enumerate(lines))


def planner_messages(question: str, max_lines: int, source: str = "web", rounds: int = 1) -> List[Dict]:
    """The start of the Planner's conversation. With several rounds it knows from the start that more can follow, so it can begin
    with what the rest depends on."""
    system = PLANNER_SYSTEM + (MORE_ROUNDS if rounds > 1 else "")
    return [{"role": "system", "content": system.format(source=SOURCES[source], max_lines=max_lines, rounds=rounds)},
            {"role": "user", "content": "Question:\n" + question}]


def report_parts(report: str) -> Dict[str, str]:
    """What a report says under "finding", "evidence" and "candidate answer"."""
    parts = re.split(r"(?im)^[ \t]*[-*]*[ \t]*(finding|evidence|candidate answer)[ \t]*:", report or "")
    found: Dict[str, str] = {}
    for label, text in zip(parts[1::2], parts[2::2]):
        if text.strip():
            found.setdefault(label.lower(), text)
    return found


def conclusion(report: str, words: int = 60) -> str:
    """The Finding and the Candidate answer of a report, without its quotes; its beginning if it has neither."""
    clip = lambda text: " ".join(text.split()[:words]) + (" ..." if len(text.split()) > words else "")  # noqa: E731
    found = report_parts(report)
    lines = ["{}: {}".format(label, clip(found[label.lower()])) for label in ("Finding", "Candidate answer") if label.lower() in found]
    return "\n".join(lines) or clip(report or "")


def results_message(t: int, rounds: int, results: Sequence[Tuple[str, str, str]], answer: Optional[str], words: int = 60) -> str:
    """What the Planner is told after round t (counted from 0), as the next message of its conversation. results: (subtask, status,
    report) of every line. Of a report that passed the evidence check it sees the conclusion, not the quotes and not the
    search behind it. answer: what the Aggregator answers from all the reports so far."""
    parts = []
    for k, (subtask, status, report) in enumerate(results):
        head = "Report {}.{} (subtask: {}):".format(t + 1, k + 1, subtask)
        parts.append(head + "\n" + conclusion(report, words) if status == E.VERIFIED else head + " " + NOT_SHOWN.get(status, status))
    return ("Round {} of at most {} is over.\n\n{}\n\nThe team's current answer: {}\n\nReply with exactly DONE, or with the subtasks "
            "of round {}.".format(t + 1, rounds, "\n\n".join(parts), answer or "(none)", t + 2))


def worker_start_messages(question: str, subtask: str, tool_calls: int, source: str = "web") -> List[Dict]:
    return [{"role": "system", "content": WORKER_SYSTEM.format(source=SOURCES[source], tool_calls=tool_calls)},
            {"role": "user", "content": "Question:\n{}\n\nYour subtask:\n{}".format(question, subtask)}]


def read_message(t: int, lines: Sequence[str], line_index: int, answer: Optional[str] = None, status: str = E.VERIFIED) -> str:
    """For the Worker of one line of the plan of round t (counted from 0). answer: the team's answer before this round; status:
    of the report, once it has been handed in."""
    end = "" if status == E.VERIFIED else READ_NOT_SHOWN.format(NOT_SHOWN[status])
    if t == 0:
        return READ_FIRST.format(plan=render_plan(lines), line=line_index + 1) + end
    return READ_LATER.format(round=t + 1, answer=answer or "(none)", plan=render_plan(lines), line=line_index + 1) + end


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
