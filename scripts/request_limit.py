"""A limit for the web requests of evaluations, against a runaway bill: what has been sent so far, and one and a half times what the
evaluations that are not finished should need.

    python scripts/request_limit.py <results> <cache> qwen3 swarm        prints the limit; the estimate goes to stderr

What a question needs is taken from the finished evaluations of the same team, for our own team from those of the team it starts from.
Without any there is nothing to go by, and the limit is 100,000 requests in total. The costs are only known for DeepSeek
(SEARCH=deepseek, 0.75 USD for 1,000 requests); Model Studio has its own prices for searching and for reading a page.
"""
from __future__ import annotations

import json
import os
import sys

QUESTIONS = {"gaia": 127, "browsecomp": 300, "browsecomp_rest": 966}
USD = {"deepseek": 0.75 / 1000}


def used(results: str, system: str) -> dict:
    """bench -> web requests per question, for the finished evaluations of a team."""
    out = {}
    for bench in QUESTIONS:
        path = os.path.join(results, "{}_{}_decompose".format(bench, system), "result.json")
        if os.path.exists(path):
            with open(path) as f:
                r = json.load(f)
            out[bench] = sum(n for k, n in r["tool_stats"].items() if k.endswith("_requests")) / max(1, r["n_questions"])
    return out


def limit(results: str, cache: str, systems) -> tuple:
    """(limit, sent so far, requests still needed or None)"""
    sent = sum(e.name.endswith(".json") for e in os.scandir(cache)) if os.path.isdir(cache) else 0
    need = 0.0
    for system in systems:
        done = used(results, system)
        known = done or (used(results, "swarm") if system.startswith("ours") else {})
        for bench, n in QUESTIONS.items():
            if bench in done:
                continue
            like = [known[b] for b in (bench, "browsecomp", "browsecomp_rest", "gaia") if b in known]
            if not like:
                return max(100000, sent + 100000), sent, None
            need += n * like[0]
    return int(sent + 1.5 * need) + 1000, sent, need


if __name__ == "__main__":
    most, so_far, need = limit(sys.argv[1], sys.argv[2], sys.argv[3:])
    usd = USD.get(os.environ.get("SEARCH", ""))
    print("web requests: {:,} so far; {}{}; it stops at {:,}".format(
        so_far, "no estimate for the rest" if need is None else "the rest should need about {:,.0f}".format(need),
        ", {:.0f} USD".format(need * usd) if usd and need is not None else "", most), file=sys.stderr)
    print(most)
