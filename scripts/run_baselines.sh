#!/usr/bin/env bash
# The two baselines of the main table and nothing else: no training, no tests, no comparison of Planners. See BASELINES.md.
#   qwen3      Planner Qwen3-4B-Instruct-2507    Workers Qwen3-4B-Instruct-2507
#   swarm      Planner SearchSwarm-30B-A3B       Workers Qwen3-4B-Instruct-2507
# on GAIA (127 questions) and BrowseComp (1,266 questions: the fixed 300 and the other 966), with web search and grading by DeepSeek.
#
#   source /data/rolemas/paths.sh
#   export DEEPSEEK_KEY_FILE=...                              # or DEEPSEEK_API_KEY
#   nohup bash scripts/run_baselines.sh > baselines.log 2>&1 &           # all GPUs of the machine; or a list like 0,1,2,3
#
# Start it again after an interruption, it goes on after the last finished batch. What was finished earlier with the same $RESULTS and
# $CACHE is kept: if GAIA and the 300 questions are there, only the 966 are run.
# Optional: MAX_REQUESTS (0: no limit): it stops when so many web requests have been sent in total, those of earlier runs included.
#           Default: 100000; once the 300 questions are finished, what has been sent plus 1.5 times what the 966 should need.
#           EXTRA: more arguments for rolemas.evaluate.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"
need MODEL SWARM GAIA BC_CSV CACHE DEEPSEEK_API_KEY
for f in "$MODEL/config.json" "$SWARM/config.json" "$GAIA" "$BC_CSV"; do
  [ -e "$f" ] || { echo "$f is not there; see step 2 of BASELINES.md" >&2; exit 1; }
done
mkdir -p "$RESULTS" "$CACHE"
if [ -z "${MAX_REQUESTS:-}" ]; then
  MAX_REQUESTS=$($PY - "$RESULTS" "$CACHE" <<'PYEOF'
import json, os, sys
results, cache = sys.argv[1:]
finished = lambda bench, system: os.path.join(results, "{}_{}_decompose".format(bench, system), "result.json")
sent = sum(e.name.endswith(".json") for e in os.scandir(cache))
limit = 100000
if all(os.path.exists(finished("browsecomp", s)) for s in ("qwen3", "swarm")):
    left = [s for s in ("qwen3", "swarm") if not os.path.exists(finished("browsecomp_rest", s))]
    asked = [sum(n for k, n in json.load(open(finished("browsecomp", s)))["tool_stats"].items() if k.endswith("_requests")) for s in left]
    need = sum(asked) * 966 / 300
    print("{} web requests so far; the questions that are left should need about {:.0f} more, {:.0f} USD".format(sent, need, need * 0.00075), file=sys.stderr)
    limit = int(sent + 1.5 * need) + 1000
print(limit)
PYEOF
  )
fi
export MODES=decompose EXTRA="--max-requests $MAX_REQUESTS ${EXTRA:-}"
git -C "$ROOT" rev-parse HEAD >> "$RESULTS/commit.txt" 2> /dev/null
SYSTEMS="qwen3 swarm" bash "$HERE/run_eval.sh" "$*"
missing=""
for out in gaia_qwen3 gaia_swarm browsecomp_qwen3 browsecomp_swarm browsecomp_rest_qwen3 browsecomp_rest_swarm; do
  [ -e "$RESULTS/${out}_decompose/result.json" ] || missing="$missing $out"
done
[ -z "$missing" ] || { echo "NOT FINISHED:$missing. Fix the cause shown above and start the same command again."; exit 1; }
echo "ALL SIX EVALUATIONS ARE FINISHED"
