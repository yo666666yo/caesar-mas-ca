"""Prompts of the three roles and of the credit reading. One shared model plays every role; a role is its prompt.

The Worker never sees the other lines of the plan: its prompts contain the question and its own subtask only, so a
(subtask, report) block executed under one plan is a valid execution of the same line in a sibling plan. The reading
does see the whole plan, through READ_SUFFIX, a user message that is appended to the Worker's context for the
reading only and never becomes part of the context an action is generated from.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

PLANNER_SYSTEM = (
    "You lead a research team that answers a hard question by searching {source}. Split the question into at most "
    "{max_lines} subtasks. Each subtask goes to one worker. A worker sees only the original question and its own "
    "subtask and works in parallel with the others, so every subtask must make sense on its own and say what to "
    "look for. Write one subtask per line, numbered '1. ', '2. ', and so on, and write nothing else. Use fewer "
    "lines when fewer are enough. Do not answer the question."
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

READ_SUFFIX = (
    "[Reading] The team's whole plan for this question is:\n{plan}\n"
    "You are working on line {line}. Estimate how much your final report will contribute to the team's answer."
)

CONTROL_SUBTASK = "Answer the original question directly: find the evidence that settles it."

SOURCES = {"web": "the web", "corpus": "a fixed document collection"}


def render_plan(lines: Sequence[str]) -> str:
    """Canonical text of a plan. Recombined plans are written this way, followed by the end token; an executed plan
    takes part in the swaps only when the Planner sampled exactly these tokens (credit.py)."""
    return "\n".join("{}. {}".format(i + 1, line) for i, line in enumerate(lines))


def planner_messages(question: str, max_lines: int, source: str = "web") -> List[Dict]:
    return [{"role": "system", "content": PLANNER_SYSTEM.format(source=SOURCES[source], max_lines=max_lines)},
            {"role": "user", "content": "Question:\n" + question}]


def worker_start_messages(question: str, subtask: str, tool_calls: int, source: str = "web") -> List[Dict]:
    return [{"role": "system", "content": WORKER_SYSTEM.format(source=SOURCES[source], tool_calls=tool_calls)},
            {"role": "user", "content": "Question:\n{}\n\nYour subtask:\n{}".format(question, subtask)}]


def read_message(lines: Sequence[str], line_index: int) -> Dict:
    return {"role": "user", "content": READ_SUFFIX.format(plan=render_plan(lines), line=line_index + 1)}


def aggregator_messages(question: str, reports: Sequence[tuple]) -> List[Dict]:
    """reports: (line_index, subtask, report_text) of the verified reports only. Reports keep the number of their
    plan line, so removing one report does not change the text of the others."""
    if reports:
        body = "\n\n".join("Report for line {} (subtask: {}):\n{}".format(k + 1, subtask, text)
                           for k, subtask, text in reports)
    else:
        body = "(no verified reports)"
    return [{"role": "system", "content": AGGREGATOR_SYSTEM},
            {"role": "user", "content": "Question:\n{}\n\n{}".format(question, body)}]


def answer_completion(gold: str) -> str:
    """The Aggregator reply whose probability is the team score."""
    return "<answer>{}</answer>".format((gold or "").strip())
