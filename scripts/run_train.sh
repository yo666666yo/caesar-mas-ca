#!/usr/bin/env bash
# Training runs, one after the other, each on all GPUs that are given; a run that was interrupted resumes from its last saved state.
#   SWARM=... MODEL=... TRAIN=... INDEX=... EMBEDDER=... bash scripts/run_train.sh "<gpus>" "<seed> <seed> ..."
# <gpus>: a list like 0,1,2,3,4,5,6,7; "" or "all": all GPUs of the machine.
# From 6 GPUs on: one process per GPU, everything is divided among them, and the Planner ($SWARM) and the Workers ($MODEL) are both
# trained with all their parameters. With fewer, the 30B Planner does not fit: it is trained with LoRA, on at most two GPUs.
# The offline search engine runs on the same GPUs while the training runs, one per machine; its log is $RUNS/search_*.log.
# Several machines with a common file system: start the same command on each of them, at the same time, with
#   NODES=2 NODE_RANK=0 (or 1) MASTER_ADDR=<name of the first machine>          (MASTER_PORT, default 29500)
# Optional: NAME (run name prefix, default rolemas), EXTRA (more rolemas.train arguments, e.g. an ablation config:
#   NAME=two_rounds EXTRA="--config configs/ablations/two_rounds.json" bash scripts/run_train.sh all "1 2 3")
set -u
. "$(dirname "$0")/env.sh"
need SWARM MODEL TRAIN INDEX EMBEDDER
[ -e "$INDEX/index.json" ] && [ -e "$TRAIN/train.jsonl" ] || { echo "$TRAIN or $INDEX is not complete; run scripts/download_assets.py again" >&2; exit 1; }
[ "$1" != all ] || set -- "" "$2"
gpus "$1"; SEEDS=$2; GPU=${GPUS//,/_}
NODES=${NODES:-1}
if [ $((COUNT * NODES)) -ge "${CREW_FROM:-6}" ]; then
  if [ "$NODES" = 1 ]; then MEET="--standalone"; else
    need NODE_RANK MASTER_ADDR
    MEET="--nnodes $NODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port ${MASTER_PORT:-29500}"
  fi
  RUN="-m torch.distributed.run $MEET --nproc_per_node $COUNT -m rolemas.train"; PLACE=""
else
  RUN="-m rolemas.train"; place "$GPUS"
fi
NAME=${NAME:-rolemas}
EXTRA=${EXTRA:-}
DEVICE=${DEVICE:-cuda}
mkdir -p "$RUNS"
cd "$ROOT" || exit 1
for seed in $SEEDS; do
  out="$RUNS/${NAME}_s${seed}"
  for attempt in 1 2 3; do
    { [ -e "$out/done.json" ] || [ -e "$out/stopped.json" ]; } && break
    engine_start "$RUNS/search_node${NODE_RANK:-0}_gpu$GPU.log" || exit 1
    echo "[$(date -u +%FT%TZ)] gpu$GPU start $NAME seed $seed attempt $attempt" >> "$RUNS/queue_gpu$GPU.log"
    CUDA_VISIBLE_DEVICES=$GPUS $PY $RUN --planner-model "$SWARM" --worker-model "$MODEL" \
      --out "$out" --seed "$seed" --device "$DEVICE" $PLACE \
      --train-data "$TRAIN/train.jsonl" --dev-data "$TRAIN/monitor.jsonl" $ENGINE_FLAGS --offload $EXTRA >> "$out.out" 2>&1
    status=$?
    echo "[$(date -u +%FT%TZ)] gpu$GPU exit $status $NAME seed $seed" >> "$RUNS/queue_gpu$GPU.log"
  done
done
