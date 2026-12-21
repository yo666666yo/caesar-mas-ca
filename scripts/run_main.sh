#!/usr/bin/env bash
# The main experiment from start to end:
#   1. check paths and keys, run the unit tests and the smoke test (once)
#   2. compare three Planners without training (scripts/planner_check.sh); go on only if a 4B Planner is good enough
#   3. train our team
#   4. evaluate the three teams of the main table on GAIA and BrowseComp and print the table
# Start it again after an interruption: finished parts are skipped and the training goes on from its last saved state.
#
#   source /data/rolemas/paths.sh
#   export DEEPSEEK_KEY_FILE=...                              # or DEEPSEEK_API_KEY: web search and grading in the evaluation
#   nohup bash scripts/run_main.sh 0 > main.log 2>&1 &        # GPU 0; "0 1" also uses GPU 1, for the 30B Planner of part 2
#
# Optional: SEED (default 1), PLANNER_CHECK=0 (leave out part 2, or go on in spite of its result), TRAIN_ONLY=1 (stop after 3, no
# key needed), EXTRA (settings for all parts, for example EXTRA="--set gen_tokens=60000" on a GPU with less than 80 GB).
echo "The Planner is now SearchSwarm-30B-A3B. Its training is being connected; in this commit only scripts/run_baselines.sh works." >&2
exit 1
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"
need WIDESEEK MODEL BCP INDEX
TRAIN_ONLY=${TRAIN_ONLY:-}
PLANNER_CHECK=${PLANNER_CHECK:-1}
[ -n "$TRAIN_ONLY" ] || need GAIA BC_CSV CACHE DEEPSEEK_API_KEY
if [ "$PLANNER_CHECK" != 0 ]; then
  [ -n "${SWARM:-}" ] && [ -e "$SWARM/config.json" ] || { echo "SearchSwarm-30B-A3B is not there. Either download it (61 GB) with
  python scripts/download_assets.py --root <root> --only swarm        and source <root>/paths.sh again,
or leave the comparison of the Planners out with PLANNER_CHECK=0" >&2; exit 1; }
fi
GPU=${1:-0}
GPU2=${2:-}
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

if [ "$PLANNER_CHECK" != 0 ]; then
  say "comparison of the Planners, results in $RESULTS/planner_*"
  status=0
  bash "$HERE/planner_check.sh" "$GPU" $GPU2 || status=$?
  if [ "$status" = 3 ]; then
    say "stopped before the training because of this result. To train the 4B Planner anyway, start again with PLANNER_CHECK=0"
    exit 3
  fi
  [ "$status" = 0 ] || { say "the comparison failed"; exit 1; }
fi

say "training, log in $RUN.out"
bash "$HERE/run_train.sh" "$GPU" "$SEED"
[ -e "$RUN/done.json" ] || { say "the training did not finish; the end of $RUN.out:"; tail -n 30 "$RUN.out"; exit 1; }
[ -n "$TRAIN_ONLY" ] && exit 0

say "evaluation, results in $RESULTS"
OURS=$RUN/final_model MODES=${MODES:-decompose} bash "$HERE/run_eval.sh" "$GPU"
say "finished"
