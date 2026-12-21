#!/usr/bin/env bash
# One queue of training runs per GPU, run in order; a run that was interrupted resumes from its last saved state.
#   WIDESEEK=... MODEL=... BCP=... INDEX=... bash scripts/run_train.sh <gpu> "<seed> <seed> ..."
# The Planner starts from $WIDESEEK, the Workers from $MODEL; the frozen Aggregator is a second copy of $MODEL.
# Optional: NAME (run name prefix, default rolemas), EXTRA (more rolemas.train arguments, e.g. an ablation config:
#   NAME=no_branching EXTRA="--config configs/ablations/no_branching.json" bash scripts/run_train.sh 1 "1 2 3")
echo "The Planner is now SearchSwarm-30B-A3B. Its training is being connected; in this commit only scripts/run_baselines.sh works." >&2
exit 1
set -u
. "$(dirname "$0")/env.sh"
need WIDESEEK MODEL BCP INDEX
GPU=$1; SEEDS=$2
NAME=${NAME:-rolemas}
EXTRA=${EXTRA:-}
DEVICE=${DEVICE:-cuda}
mkdir -p "$RUNS"
cd "$ROOT" || exit 1
for seed in $SEEDS; do
  out="$RUNS/${NAME}_s${seed}"
  for attempt in 1 2 3; do
    { [ -e "$out/done.json" ] || [ -e "$out/stopped.json" ]; } && break
    echo "[$(date -u +%FT%TZ)] gpu$GPU start $NAME seed $seed attempt $attempt" >> "$RUNS/queue_gpu$GPU.log"
    CUDA_VISIBLE_DEVICES=$GPU $PY -m rolemas.train --planner-model "$WIDESEEK" --worker-model "$MODEL" \
      --out "$out" --seed "$seed" --device "$DEVICE" \
      --train-kind bcp --train-data "$BCP" --search bm25 --index "$INDEX" --offload $EXTRA >> "$out.out" 2>&1
    echo "[$(date -u +%FT%TZ)] gpu$GPU exit $? $NAME seed $seed" >> "$RUNS/queue_gpu$GPU.log"
  done
done
