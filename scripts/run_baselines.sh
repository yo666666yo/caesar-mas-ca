#!/usr/bin/env bash
# The two baselines of the main table and nothing else: no training, no tests, no comparison of Planners. See BASELINES.md.
#   qwen3      Planner Qwen3-4B-Instruct-2507    Workers Qwen3-4B-Instruct-2507
#   wideseek   Planner WideSeek-R1-4b            Workers Qwen3-4B-Instruct-2507
# on GAIA (127 questions) and BrowseComp (300 questions), with web search by Tavily and grading by DeepSeek.
#
#   source /data/rolemas/paths.sh
#   export TAVILY_KEY_FILE=... DEEPSEEK_KEY_FILE=...          # or TAVILY_API_KEY and DEEPSEEK_API_KEY
#   nohup bash scripts/run_baselines.sh 0 > baselines.log 2>&1 &         # GPU 0; "0 1": one team on each GPU
#
# Start it again after an interruption, it goes on after the last finished batch.
# Optional: MAX_REQUESTS (default 50000; 0: no limit): it stops when so many web requests have been sent in total.
#           EXTRA, for example EXTRA="--set gen_tokens=35000" on a GPU with 24 GB.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"
need MODEL WIDESEEK GAIA BC_CSV BCP CACHE TAVILY_API_KEY DEEPSEEK_API_KEY
for f in "$MODEL/config.json" "$WIDESEEK/config.json" "$GAIA" "$BC_CSV" "$BCP/echo_bcp_train.parquet"; do
  [ -e "$f" ] || { echo "$f is not there; see step 2 of BASELINES.md" >&2; exit 1; }
done
export MODES=decompose EXTRA="--max-requests ${MAX_REQUESTS:-50000} ${EXTRA:-}"
mkdir -p "$RESULTS"
git -C "$ROOT" rev-parse HEAD > "$RESULTS/commit.txt" 2> /dev/null
if [ $# -ge 2 ]; then
  SYSTEMS=qwen3 bash "$HERE/run_eval.sh" "$1" &
  SYSTEMS=wideseek bash "$HERE/run_eval.sh" "$2" &
  wait
else
  SYSTEMS="qwen3 wideseek" bash "$HERE/run_eval.sh" "${1:-0}"
fi
missing=""
for out in gaia_qwen3 gaia_wideseek browsecomp_qwen3 browsecomp_wideseek; do
  [ -e "$RESULTS/${out}_decompose/result.json" ] || missing="$missing $out"
done
[ -z "$missing" ] || { echo "NOT FINISHED:$missing. Fix the cause shown above and start the same command again."; exit 1; }
echo "ALL FOUR EVALUATIONS ARE FINISHED"
