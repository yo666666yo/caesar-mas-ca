"""Evidence check of a Worker report: every quoted passage must occur in the text that this Worker was shown.

The check needs no reference answer and no judge model (it is string matching), so it runs in training and at
inference alike. Statuses:
  verified     at least one quote, and every quote occurs in the shown text  -> the report reaches the Aggregator
  fabricated   some quote does not occur in the shown text                    -> discarded; credited with c_min
  unsupported  no quote of at least MIN_QUOTE_CHARS characters                 -> discarded
  empty        nothing was handed in                                           -> discarded
A discarded report adds nothing to the team score, but the Planner is told, so the later rounds may still be better for it.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

MIN_QUOTE_CHARS = 15

VERIFIED, FABRICATED, UNSUPPORTED, EMPTY = "verified", "fabricated", "unsupported", "empty"

_QUOTE_MAP = {ord(a): b for a, b in (("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u00ab", '"'),
                                    ("\u00bb", '"'), ("\u2018", "'"), ("\u2019", "'"), ("\u2013", "-"),
                                    ("\u2014", "-"), ("\u00a0", " "))}
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.+|\u2026)\s*")


def normalize(text: str) -> str:
    """Case, whitespace, quote and dash variants are ignored; every other character must match."""
    text = unicodedata.normalize("NFKC", text or "").translate(_QUOTE_MAP).lower()
    return " ".join(text.split())


def extract_quotes(report: str) -> List[str]:
    """Double-quoted spans on the 'Evidence:' lines of a report."""
    quotes: List[str] = []
    for line in (report or "").translate(_QUOTE_MAP).splitlines():
        if not re.match(r"^\s*[-*]?\s*evidence\b", line, flags=re.I):
            continue
        quotes += re.findall(r'"([^"]+)"', line)
    return [q.strip() for q in quotes if q.strip()]


def quote_found(quote: str, haystack: str) -> bool:
    """A quote may skip text with '...'; every part must occur, in order."""
    pos = 0
    for part in _ELLIPSIS.split(normalize(quote)):
        part = part.strip(" .,;:")
        if not part:
            continue
        at = haystack.find(part, pos)
        if at < 0:
            return False
        pos = at + len(part)
    return True


def check_report(report: str, shown_texts: Iterable[str]) -> str:
    if not (report or "").strip():
        return EMPTY
    quotes = [q for q in extract_quotes(report) if len(normalize(q)) >= MIN_QUOTE_CHARS]
    if not quotes:
        return UNSUPPORTED
    haystack = normalize(" \n ".join(shown_texts))
    return VERIFIED if all(quote_found(q, haystack) for q in quotes) else FABRICATED
