"""Compare the Planners of scripts/planner_check.sh, question by question.

    python scripts/compare_planners.py results

Exit status 3 when SearchSwarm-30B-A3B is at least MARGIN points better than the better one of the two 4B Planners. With 200
questions the difference between two Planners has a standard error of 3 to 4 points, so less than that says little.
"""
from __future__ import annotations

import json
import os
import sys

MARGIN = 8.0
NAMES = [("qwen3", "Qwen3-4B"), ("wideseek", "WideSeek-R1-4b"), ("swarm", "SearchSwarm-30B-A3B"),
         ("swarm_think", "SearchSwarm-30B-A3B, thinking")]


def load(root, name):
    folder = os.path.join(root, "planner_" + name)
    if not os.path.exists(os.path.join(folder, "result.json")):
        return None
    with open(os.path.join(folder, "result.json")) as f, open(os.path.join(folder, "per_question.json")) as g:
        return json.load(f), {q: v["greedy"][0] for q, v in json.load(g).items()}


def difference(a, b):
    """(mean, standard error) in points of the paired difference a - b"""
    d = [100.0 * (a[q] - b[q]) for q in a if q in b]
    m = sum(d) / len(d)
    return m, (sum((x - m) ** 2 for x in d) / max(1, len(d) - 1) / len(d)) ** 0.5


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    found = {key: load(root, key) for key, _ in NAMES}
    print("{:32s} {:>9s} {:>7s} {:>8s}   accuracy if stopped after round".format("Planner", "accuracy", "rounds", "Workers"))
    for key, name in NAMES:
        if found[key]:
            r = found[key][0]
            curve = r["greedy_accuracy_after_round"]
            print("{:32s} {:9.1f} {:7.1f} {:8.1f}   {}".format(
                name, 100 * r["greedy_accuracy"], r["greedy_rounds"]["mean"], r["greedy_cost"]["workers_run_per_question"],
                "  ".join("{}: {:.1f}".format(m, 100 * curve[m]) for m in sorted(curve, key=int))))
    small = [k for k in ("qwen3", "wideseek") if found[k]]
    large = [k for k in ("swarm", "swarm_think") if found[k]]
    if not small or not large:
        print("nothing to compare yet")
        return 0
    accuracy = lambda k: found[k][0]["greedy_accuracy"]  # noqa: E731
    a, b = max(large, key=accuracy), max(small, key=accuracy)
    m, se = difference(found[a][1], found[b][1])
    names = dict(NAMES)
    print("\n{} - {}: {:+.1f} points (standard error {:.1f}, {} questions)".format(names[a], names[b], m, se, len(found[a][1])))
    if m >= MARGIN:
        print("At least {:.0f} points: the 4B Planner limits the team. Please send this table back before training anything: training "
              "a 30B Planner needs another setup than this repository has.".format(MARGIN))
        return 3
    print("Less than {:.0f} points: the training starts from WideSeek-R1-4b as planned.".format(MARGIN))
    return 0


if __name__ == "__main__":
    sys.exit(main())
