#!/usr/bin/env bash
# The main experiment from start to end, on one GPU:
#   1. check paths and keys, run the unit tests and the smoke test (once)
#   2. train our team
#   3. evaluate the three teams of the main table on GAIA and BrowseComp and print the table
# Start it again after an interruption: finished parts are skipped and the training goes on from its last saved state.
#
#   source /data/rolemas/paths.sh
#   export TAVILY_KEY_FILE=... DEEPSEEK_KEY_FILE=...          # or TAVILY_API_KEY and DEEPSEEK_API_KEY
#   nohup bash scripts/run_main.sh 0 > main.log 2>&1 &
#
# Optional: SEED (default 1), TRAIN_ONLY=1 (stop after 2, no keys needed), EXTRA (settings for training and evaluation alike, for
# example EXTRA="--set gen_tokens=60000" on a GPU with less than 80 GB).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"
need WIDESEEK MODEL BCP INDEX
TRAIN_ONLY=${TRAIN_ONLY:-}
[ -n "$TRAIN_ONLY" ] || need GAIA BC_CSV CACHE TAVILY_API_KEY DEEPSEEK_API_KEY
GPU=${1:-0}
SEED=${SEED:-1}
export EXTRA=${EXTRA:-}
RUN=$RUNS/rolemas_s$SEED
mkdir -p "$RUNS" "$RESULTS"
cd "$ROOT"
say() { echo "[$(date '+%F %T')] $*"; }

if [ ! -e "$RUNS/checked" ]; then
  say "unit tests"
  $PY -m unittest discover -s tests -t . || { say "the unit tests failed"; exit 1; }
  say "smoke test"
  bash "$HERE/smoke.sh" "$GPU" || { say "the smoke test failed; its output is above and in $RESULTS/smoke_*.out"; exit 1; }
  touch "$RUNS/checked"
fi

say "training, log in $RUN.out"
bash "$HERE/run_train.sh" "$GPU" "$SEED"
[ -e "$RUN/done.json" ] || { say "the training did not finish; the end of $RUN.out:"; tail -n 30 "$RUN.out"; exit 1; }
[ -n "$TRAIN_ONLY" ] && exit 0

say "evaluation, results in $RESULTS"
OURS=$RUN/final_model MODES=${MODES:-decompose} bash "$HERE/run_eval.sh" "$GPU"
say "finished"
