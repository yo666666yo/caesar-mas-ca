#!/usr/bin/env bash
# Which Planner should the training start from? Inference only: the Planners work with the same Workers, the same frozen Aggregator
# and the same protocol (at most 20 rounds) on 200 fixed training questions of BrowseComp-Plus, with the local corpus.
#   qwen3         $MODEL       Qwen3-4B-Instruct-2507
#   wideseek      $WIDESEEK    WideSeek-R1-4b, where the main experiment starts
#   swarm         $SWARM       SearchSwarm-30B-A3B, thinking off like the others
#   swarm_think   $SWARM       the same with thinking on: it was fine-tuned from Tongyi-DeepResearch, a thinking model
#   bash scripts/planner_check.sh <gpu> [<second gpu, for the 30B Planner>]
# On one 80 GB GPU the 30B Planner (61 GB) waits in CPU memory while the Workers are working.
# Answers are graded by DeepSeek when DEEPSEEK_API_KEY is set, otherwise by the string rule. Finished parts are skipped.
# Exit status: 0 keep the 4B Planner; 3 the 30B Planner is at least 8 points better than the better 4B Planner.
set -u
. "$(dirname "$0")/env.sh"
need MODEL WIDESEEK SWARM BCP INDEX
GPU=${1:-0}; GPU2=${2:-}
PLANNERS=${PLANNERS:-"qwen3 wideseek swarm swarm_think"}
EXTRA=${EXTRA:-}
DEVICE=${DEVICE:-cuda}
JUDGE=none; [ -n "${DEEPSEEK_API_KEY:-}" ] && JUDGE=deepseek
mkdir -p "$RESULTS"
cd "$ROOT" || exit 1
for name in $PLANNERS; do
  gpus=$GPU; flags=""
  case $name in
    qwen3)              planner=$MODEL ;;
    wideseek)           planner=$WIDESEEK ;;
    swarm|swarm_think)
      planner=$SWARM
      [ -e "$SWARM/config.json" ] || { echo "$SWARM is not there: python scripts/download_assets.py --root <root> --only swarm" >&2; exit 1; }
      if [ -n "$GPU2" ]; then gpus=$GPU,$GPU2; flags="--planner-device cuda:1"; else flags="--planner-parked"; fi
      [ "$name" = swarm_think ] && flags="$flags --planner-thinking --planner-max-new 2048" ;;
    *) echo "unknown Planner $name" >&2; exit 1 ;;
  esac
  out="$RESULTS/planner_$name"
  [ -e "$out/result.json" ] && continue
  echo "[$(date '+%F %T')] planner check: $name"
  CUDA_VISIBLE_DEVICES=$gpus $PY -m rolemas.evaluate --bench planner_check --data "$BCP" --planner-model "$planner" \
    --worker-model "$MODEL" --aggregator-model "$MODEL" --search bm25 --index "$INDEX" --judge $JUDGE --device "$DEVICE" --batch 200 \
    --out "$out" $EXTRA $flags > "$out.out" 2>&1 || { echo "FAILED: see $out.out" >&2; exit 1; }
done
$PY scripts/compare_planners.py "$RESULTS"
