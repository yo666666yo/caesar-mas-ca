#!/usr/bin/env bash
# One queue of training runs per GPU, run in order; a run that was interrupted resumes from its last saved state.
#   SWARM=... MODEL=... BCP=... INDEX=... bash scripts/run_train.sh <gpu>[,<second gpu>] "<seed> <seed> ..."
# The Planner starts from $SWARM (LoRA), the Workers from $MODEL (all parameters); the frozen Aggregator is a second copy of $MODEL.
# With one GPU the Planner and the others take turns on it; with two the Planner has the second one for itself.
# Optional: NAME (run name prefix, default rolemas), EXTRA (more rolemas.train arguments, e.g. an ablation config:
#   NAME=two_rounds EXTRA="--config configs/ablations/two_rounds.json" bash scripts/run_train.sh 1 "1 2 3")
set -u
. "$(dirname "$0")/env.sh"
need SWARM MODEL BCP INDEX
place "$1"; SEEDS=$2; GPU=${1/,/_}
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
    CUDA_VISIBLE_DEVICES=$GPUS $PY -m rolemas.train --planner-model "$SWARM" --worker-model "$MODEL" \
      --out "$out" --seed "$seed" --device "$DEVICE" $PLACE \
      --train-kind bcp --train-data "$BCP" --search bm25 --index "$INDEX" --offload $EXTRA >> "$out.out" 2>&1
    echo "[$(date -u +%FT%TZ)] gpu$GPU exit $? $NAME seed $seed" >> "$RUNS/queue_gpu$GPU.log"
  done
done
