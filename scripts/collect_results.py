"""Print the main table from results/<bench>_<system>_<mode>/result.json (accuracy by the LLM judge, in %).

    python scripts/collect_results.py results

BrowseComp is evaluated in two parts, the fixed 300 questions (browsecomp) and the other 966 (browsecomp_rest). BC is the accuracy on
all 1,266 and stays empty until both parts are there; BC-300 is that on the 300, for comparisons with the ablations.
The results must come from one protocol (bailian-v2/README.md): with results of v1 and v2 there is no table.
"""
from __future__ import annotations

import json
import os
import sys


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


def protocols(root):
    """protocol -> the evaluations of the table that were made with it; v1 has no name in result.json."""
    out = {}
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if name.startswith(("gaia_", "browsecomp_")) and load(root, name):
            out.setdefault(load(root, name).get("protocol", "v1"), []).append(name)
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    made = protocols(root)
    if len(made) > 1:
        sys.exit("The results in {} come from different protocols and cannot be compared:\n{}".format(
            root, "\n".join("  {}: {}".format(p, ", ".join(names)) for p, names in made.items())))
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
    print("\nProtocol: {}".format(*made or ["--"]))


if __name__ == "__main__":
    main()
