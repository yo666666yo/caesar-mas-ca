"""Print the main table from results/<bench>_<system>_<mode>/result.json (accuracy by the LLM judge, in %).

    python scripts/collect_results.py results
"""
from __future__ import annotations

import json
import os
import sys


def load(root, name):
    path = os.path.join(root, name, "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def pct(x):
    return "  --  " if x is None else "{:6.2f}".format(100 * x)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    benches = ("gaia", "browsecomp")
    systems = [("qwen3", "Qwen3-4B / Qwen3-4B"), ("wideseek", "WideSeek-R1-4b / Qwen3-4B"), ("ours", "RoleMAS / RoleMAS")]
    more = [("ours_planner", "RoleMAS / Qwen3-4B"), ("ours_worker", "WideSeek-R1-4b / RoleMAS"),
            ("wideseek_think", "WideSeek think / Qwen3-4B")]                                 # printed once they exist
    systems += [s for s in more if any(load(root, "{}_{}_decompose".format(b, s[0])) for b in benches)]
    print("{:26s} | {:>6s} {:>6s} {:>6s} {:>6s} {:>6s} {:>6s} | {:>6s} {:>6s} {:>6s}".format(
        "Planner / Workers", "G-L1", "G-L2", "G-L3", "G-all", "G-ctl", "G-gain", "BC", "BC-ctl", "BCgain"))
    for key, name in systems:
        cells = []
        g, gc = load(root, "gaia_{}_decompose".format(key)), load(root, "gaia_{}_control".format(key))
        for lv in ("1", "2", "3"):
            cells.append(pct(g.get("greedy_accuracy_level_" + lv) if g else None))
        ga, gca = (g or {}).get("greedy_accuracy"), (gc or {}).get("greedy_accuracy")
        cells += [pct(ga), pct(gca), pct(ga - gca if ga is not None and gca is not None else None)]
        b, bc = load(root, "browsecomp_{}_decompose".format(key)), load(root, "browsecomp_{}_control".format(key))
        ba, bca = (b or {}).get("greedy_accuracy"), (bc or {}).get("greedy_accuracy")
        cells += [pct(ba), pct(bca), pct(ba - bca if ba is not None and bca is not None else None)]
        print("{:26s} | {} {} {} {} {} {} | {} {} {}".format(name, *cells))
    print("\nAccuracy if the team had to stop after round 1, 2, 4, 8, and at the end (rounds on average)")
    for key, name in systems:
        cells = []
        for b in benches:
            r = load(root, "{}_{}_decompose".format(b, key)) or {}
            curve = r.get("greedy_accuracy_after_round") or {}
            cells.append(" ".join(pct(curve[m]) for m in sorted(curve, key=int)) or pct(None))
            cells.append("{:.1f}".format(r["greedy_rounds"]["mean"]) if r.get("greedy_rounds") else "--")
        print("{:26s} | GAIA {} ({}) | BrowseComp {} ({})".format(name, *cells))


if __name__ == "__main__":
    main()
