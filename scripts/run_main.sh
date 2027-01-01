#!/usr/bin/env bash
# The main experiment and nothing else:
#   1. train our team
#   2. evaluate the three teams of the main table on GAIA and BrowseComp and print the table (SYSTEMS=ours: only our team, when the
#      baselines are finished or run elsewhere at the same time)
# Start it again after an interruption: finished parts are skipped and the training goes on from its last saved state.
# The two baselines need no training: scripts/run_baselines.sh runs them alone, and this script skips what they have finished.
#
#   source /data/rolemas/paths.sh
#   ls ~/.rolemas/bailian_key ~/.rolemas/bailian_workspace       # Model Studio: web search and grading in the evaluation (scripts/env.sh)
#   nohup bash scripts/run_main.sh > main.log 2>&1 &          # all GPUs of the machine; or a list like 0,1,2,3,4,5,6,7
#
# Several machines: see scripts/run_train.sh. Only the first one goes on with the evaluation.
# Optional: SEED (default 1), TRAIN_ONLY=1 (stop after 1, no key needed), EXTRA (settings for all parts, for example
# EXTRA="--set rounds=8"), MAX_REQUESTS (the evaluation stops when so many web requests have been sent in total, 0: no limit;
# default: see scripts/request_limit.py).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"
need SWARM MODEL TRAIN INDEX EMBEDDER
TRAIN_ONLY=${TRAIN_ONLY:-}
[ -n "$TRAIN_ONLY" ] || { need GAIA BC_CSV CACHE; need_keys; }
[ -e "$SWARM/config.json" ] || { echo "$SWARM is not there; download it (61 GB) with
  python scripts/download_assets.py --root <root> --only swarm" >&2; exit 1; }
GPU=${*:-}
SEED=${SEED:-1}
export EXTRA=${EXTRA:-}
RUN=$RUNS/rolemas_s$SEED
mkdir -p "$RUNS" "$RESULTS"
cd "$ROOT"
say() { echo "[$(date '+%F %T')] $*"; }

say "training, log in $RUN.out"
bash "$HERE/run_train.sh" "$GPU" "$SEED"
[ -e "$RUN/done.json" ] || { say "the training did not finish; the end of $RUN.out:"; tail -n 30 "$RUN.out"; exit 1; }
{ [ -n "$TRAIN_ONLY" ] || [ "${NODE_RANK:-0}" != 0 ]; } && exit 0

say "evaluation, results in $RESULTS"
export SYSTEMS=${SYSTEMS:-"qwen3 swarm ours"}
MAX_REQUESTS=${MAX_REQUESTS:-$($PY "$HERE/request_limit.py" "$RESULTS" "$CACHE" $SYSTEMS)}
OURS=$RUN/final_model MODES=${MODES:-decompose} EXTRA="--max-requests $MAX_REQUESTS $EXTRA" bash "$HERE/run_eval.sh" "$GPU"
say "finished"
