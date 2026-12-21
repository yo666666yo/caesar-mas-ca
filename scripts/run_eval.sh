#!/usr/bin/env bash
# The main table, on GAIA and on the fixed 300 BrowseComp questions, each in decompose and in control mode:
#   qwen3           Planner $MODEL          Workers $MODEL
#   swarm           Planner $SWARM          Workers $MODEL          the team our training starts from
#   ours            Planner $OURS/planner   Workers $OURS/worker    the same team after our training
# Every team works in at most 20 rounds, until its Planner writes DONE, and is answered by the same frozen Aggregator, $MODEL.
# Two more teams replace one role at a time (role table):
#   ours_planner    Planner $OURS/planner   Workers $MODEL
#   ours_worker     Planner $SWARM          Workers $OURS/worker
# Every Planner writes its plans directly, without thinking, as in our training. The 30B Planner needs a GPU with 80 GB. With one GPU
# it waits in CPU memory while the Workers are working; with two it has the second one for itself.
#   MODEL=<Qwen3-4B-Instruct-2507> SWARM=<SearchSwarm-30B-A3B> OURS=<runs/rolemas_s1/final_model> \
#   GAIA=<metadata.parquet> BC_CSV=<browse_comp_test_set.csv> BCP=<browsecomp-plus dir> CACHE=<shared cache dir> \
#   bash scripts/run_eval.sh <gpu>[,<second gpu>]
# Key: DEEPSEEK_API_KEY in the environment (or DEEPSEEK_KEY_FILE, see scripts/env.sh), for the web search and for grading.
# Optional: SYSTEMS (default "qwen3 swarm ours"), BENCHES (default "gaia browsecomp"),
#           MODES (default "decompose control"), EXTRA (more arguments, e.g. "--config configs/ablations/single_round.json").
# Start it again after an interruption: finished evaluations are skipped, unfinished ones go on after their last finished batch.
set -u
. "$(dirname "$0")/env.sh"
need MODEL CACHE DEEPSEEK_API_KEY
SEARCH=${SEARCH:-deepseek}                              # the same service for all teams that are compared
[ "$SEARCH" != tavily ] || need TAVILY_API_KEY
SYSTEMS=${SYSTEMS:-"qwen3 swarm ours"}
BENCHES=${BENCHES:-"gaia browsecomp"}
MODES=${MODES:-"decompose control"}
EXTRA=${EXTRA:-}
DEVICE=${DEVICE:-cuda}
place "${1:-0}"
mkdir -p "$RESULTS" "$CACHE"
cd "$ROOT" || exit 1
trained() {                                             # a finished run has one directory per role
  need OURS
  need SWARM
  [ -e "$OURS/planner/lora.json" ] && [ -e "$OURS/worker/config.json" ] || {
    echo "$OURS does not hold a trained Planner and trained Workers; OURS must be <run>/final_model" >&2; exit 1; }
}
for bench in $BENCHES; do
  case $bench in
    gaia)       need GAIA; data="--bench gaia --data $GAIA" ;;
    browsecomp) need BC_CSV BCP; data="--bench browsecomp --data $BC_CSV --exclude-train $BCP" ;;
    *) echo "unknown bench $bench" >&2; exit 1 ;;
  esac
  for system in $SYSTEMS; do
    flags="$PLACE"
    case $system in
      qwen3)          planner=$MODEL; worker=$MODEL; flags="" ;;
      swarm)          need SWARM; planner=$SWARM; worker=$MODEL ;;
      ours)           trained; planner=$OURS/planner; worker=$OURS/worker; flags="$PLACE --planner-base $SWARM" ;;
      ours_planner)   trained; planner=$OURS/planner; worker=$MODEL; flags="$PLACE --planner-base $SWARM" ;;
      ours_worker)    trained; need SWARM; planner=$SWARM; worker=$OURS/worker ;;
      *) echo "unknown system $system" >&2; exit 1 ;;
    esac
    for mode in $MODES; do
      out="$RESULTS/${bench}_${system}_${mode}"
      [ -e "$out/result.json" ] && continue
      echo "[$(date -u +%FT%TZ)] $bench $system $mode"
      CUDA_VISIBLE_DEVICES=$GPUS $PY -m rolemas.evaluate $data --planner-model "$planner" --worker-model "$worker" \
        --aggregator-model "$MODEL" --mode "$mode" --search "$SEARCH" --cache "$CACHE" --judge deepseek --out "$out" --device "$DEVICE" $flags $EXTRA \
        >> "$out.out" 2>&1
      status=$?
      [ $status = 0 ] || { echo "FAILED: $out.out ends with"; tail -n 3 "$out.out"; } >&2
      [ $status != 75 ] || exit 75                      # a web service refuses or the limit of requests is reached
    done
  done
done
$PY scripts/collect_results.py "$RESULTS"
