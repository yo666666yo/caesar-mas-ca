"""Print the main table from results/<bench>_<system>_<mode>/result.json (accuracy by the LLM judge, in %).

    python scripts/collect_results.py results
    python scripts/collect_results.py results --check v2 deepseek      only look: is everything there made with this protocol and search?

BrowseComp is evaluated in two parts, the fixed 300 questions (browsecomp) and the other 966 (browsecomp_rest). BC is the accuracy on
all 1,266 and stays empty until both parts are there; BC-300 is that on the 300, for comparisons with the ablations.
The teams of a table must be evaluated with the same protocol (v1 or v2, see README), the same web search and the same filter against
leaked questions (rolemas/leaks.py). Results from before 2027-01-01 had no filter: many of the pages that the teams read held the question
and the answer, so these scores say little.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rolemas.leaks import the_filter  # noqa: E402


def load(root, name):
    path = os.path.join(root, name, "result.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def together(parts):
    """One result for the questions of several evaluations; {} if one of them is missing."""
    if not all(parts):
        return {}
    n = sum(r["n_questions"] for r in parts)
    mean = lambda get: sum(get(r) * r["n_questions"] for r in parts) / n  # noqa: E731
    return {"n_questions": n, "greedy_accuracy": mean(lambda r: r["greedy_accuracy"]),
            "greedy_accuracy_after_round": {m: mean(lambda r: r["greedy_accuracy_after_round"][m]) for m in parts[0]["greedy_accuracy_after_round"]},
            "greedy_rounds": {"mean": mean(lambda r: r["greedy_rounds"]["mean"])}}


def pct(x):
    return "  --  " if x is None else "{:6.2f}".format(100 * x)


def made_with(root):
    """(protocol, search, filter) -> names of the finished evaluations. Older results do not say which search it was: with v1 always that of
    DeepSeek, with v2 that of Alibaba Cloud (Bailian), which the run of 2026-12-25 used."""
    out = {}
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        r = load(root, name) if name.startswith(("gaia_", "browsecomp_")) else {}
        if r:
            v2 = r.get("protocol") == "numbered-web-v2"
            key = "v2" if v2 else "v1", r.get("search") or ("bailian" if v2 else "deepseek"), r.get("leak_filter") or "none"
            out.setdefault(key, []).append(name)
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    made = made_with(root)
    if sys.argv[2:3] == ["--check"]:
        now = (*sys.argv[3:5], the_filter().version)
        other = {k: names for k, names in made.items() if k != now}
        for key, names in other.items():
            print("{} holds results of protocol {}, search {}, leak filter {}: {}".format(root, *key, ", ".join(names)), file=sys.stderr)
        sys.exit("They cannot be compared with protocol {}, search {}, leak filter {}. Use another RESULTS, or MIXED=1 to go on all the same.".format(
            *now) if other else 0)
    systems = [("qwen3", "Qwen3-4B / Qwen3-4B"), ("swarm", "SearchSwarm-30B / Qwen3-4B"), ("ours", "RoleMAS / RoleMAS")]
    more = [("ours_planner", "RoleMAS / Qwen3-4B"), ("ours_worker", "SearchSwarm-30B / RoleMAS")]      # printed once they exist
    systems += [s for s in more if any(load(root, "{}_{}_decompose".format(b, s[0])) for b in ("gaia", "browsecomp"))]
    print("{:26s} | {:>6s} {:>6s} {:>6s} {:>6s} {:>6s} {:>6s} | {:>6s} {:>6s} {:>6s} {:>6s}".format(
        "Planner / Workers", "G-L1", "G-L2", "G-L3", "G-all", "G-ctl", "G-gain", "BC", "BC-300", "BC-ctl", "BCgain"))
    minus = lambda a, b: a - b if a is not None and b is not None else None  # noqa: E731
    all_of_bc = {}
    for key, name in systems:
        g, g_control = load(root, "gaia_{}_decompose".format(key)), load(root, "gaia_{}_control".format(key))
        b, b_control = load(root, "browsecomp_{}_decompose".format(key)), load(root, "browsecomp_{}_control".format(key))
        all_of_bc[key] = together([b, load(root, "browsecomp_rest_{}_decompose".format(key))])
        score = lambda r: r.get("greedy_accuracy")  # noqa: E731
        cells = [g.get("greedy_accuracy_level_" + level) for level in "123"]
        cells += [score(g), score(g_control), minus(score(g), score(g_control))]
        cells += [score(all_of_bc[key]), score(b), score(b_control), minus(score(b), score(b_control))]
        print("{:26s} | {} {} {} {} {} {} | {} {} {} {}".format(name, *map(pct, cells)))
    print("\nAccuracy if the team had to stop after round 1, 2, 4, 8, and at the end (rounds on average)")
    for key, name in systems:
        cells = []
        for r in (load(root, "gaia_{}_decompose".format(key)), all_of_bc[key] or load(root, "browsecomp_{}_decompose".format(key))):
            curve = r.get("greedy_accuracy_after_round") or {}
            cells.append(" ".join(pct(curve[m]) for m in sorted(curve, key=int)) or pct(None))
            cells.append("{:.1f}".format(r["greedy_rounds"]["mean"]) if r.get("greedy_rounds") else "--")
        note = "" if all_of_bc[key] or cells[3] == "--" else ", only the 300 questions"
        print("{:26s} | GAIA {} ({}) | BrowseComp {} ({}{})".format(name, *cells, note))
    print("\n" + "\n".join("Protocol {}, web search {}, leak filter {}: {}".format(*k, ", ".join(names) if len(made) > 1 else "all")
                           for k, names in made.items()))
    if len(made) > 1:
        print("NOTE: these results come from different protocols, searches or filters and cannot be compared with each other.")
    if any(k[2] == "none" for k in made):
        print("NOTE: without a leak filter the teams could find the questions together with their answers; do not use these scores.")


if __name__ == "__main__":
    main()
