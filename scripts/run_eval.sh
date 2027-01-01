#!/usr/bin/env bash
# The main table, on GAIA (127 questions) and on BrowseComp (all 1,266), each in decompose and in control mode:
#   qwen3           Planner $MODEL          Workers $MODEL
#   swarm           Planner $SWARM          Workers $MODEL          the team our training starts from
#   ours            Planner $OURS/planner   Workers $OURS/worker    the same team after our training
# Every team works in at most 20 rounds, until its Planner writes DONE, and is answered by the same frozen Aggregator, $MODEL.
# Two more teams replace one role at a time (role table):
#   ours_planner    Planner $OURS/planner   Workers $MODEL
#   ours_worker     Planner $SWARM          Workers $OURS/worker
# Every Planner writes its plans directly, without thinking, as in our training.
# All GPUs are used: the questions are divided among several programs, one per GPU, or one per pair of GPUs when the 30B Planner takes
# part (80 GB each). With a single GPU it waits in CPU memory while the Workers are working.
#   MODEL=<Qwen3-4B-Instruct-2507> SWARM=<SearchSwarm-30B-A3B> OURS=<runs/rolemas_s1/final_model> \
#   GAIA=<metadata.parquet> BC_CSV=<browse_comp_test_set.csv> CACHE=<shared cache dir> \
#   bash scripts/run_eval.sh [<gpus>, like 0,1,2,3; default: all GPUs of the machine]
# All teams are evaluated with the v2 protocol, like the baselines of the main table, and need the key of Model Studio for the web search
# and the grading: see scripts/env.sh, also for SEARCH=deepseek, the first protocol (v1).
# BrowseComp comes in two parts: "browsecomp", the fixed 300 questions, which are enough for the ablations, the role table and the control
# mode, and "browsecomp_rest", the other 966. The table at the end puts them together.
# Optional: SYSTEMS (default "qwen3 swarm ours"), BENCHES (default "gaia browsecomp browsecomp_rest"),
#           MODES (default "decompose control"), EXTRA (more arguments, e.g. "--config configs/ablations/single_round.json").
# Start it again after an interruption: finished evaluations are skipped, unfinished ones go on after their last finished batch.
set -u
. "$(dirname "$0")/env.sh"
need MODEL CACHE
need_keys
if [ "$SEARCH" = bailian ]; then                        # the same service and protocol for all teams that are compared
  EVALUATE="$ROOT/bailian-v2/bridge.py -m rolemas.evaluate --search deepseek"       # the bridge puts its tools in the place of these
else
  EVALUATE="-m rolemas.evaluate --search $SEARCH"
fi
SYSTEMS=${SYSTEMS:-"qwen3 swarm ours"}
BENCHES=${BENCHES:-"gaia browsecomp browsecomp_rest"}
MODES=${MODES:-"decompose control"}
EXTRA=${EXTRA:-}
DEVICE=${DEVICE:-cuda}
gpus "${1:-}"
mkdir -p "$RESULTS" "$CACHE"
cd "$ROOT" || exit 1
RUNNING=""                                              # the programs stop with this script, and before the services they use
trap 'kill $RUNNING 2> /dev/null; broker_stop' EXIT
trained() {                                             # a finished run has one directory per role
  need OURS
  need SWARM
  { [ -e "$OURS/planner/lora.json" ] || [ -e "$OURS/planner/config.json" ]; } && [ -e "$OURS/worker/config.json" ] || {
    echo "$OURS does not hold a trained Planner and trained Workers; OURS must be <run>/final_model" >&2; exit 1; }
}
same_protocol() {                                       # <result.json> of an evaluation that is finished
  local v2=no; grep -q '"protocol": "numbered-web-v2"' "$1" && v2=yes
  [ "$v2 $SEARCH" = "yes bailian" ] || { [ $v2 = no ] && [ "$SEARCH" != bailian ]; } || {
    echo "$1 was made with the other protocol (v2: $v2), SEARCH is $SEARCH. Results of v1 and v2 cannot be in one table: use another RESULTS." >&2
    exit 1; }
}
for bench in $BENCHES; do
  case $bench in
    gaia)            need GAIA; data="--bench gaia --data $GAIA" ;;
    browsecomp)      need BC_CSV; data="--bench browsecomp --data $BC_CSV" ;;
    browsecomp_rest) need BC_CSV; data="--bench browsecomp --data $BC_CSV --rest" ;;
    *) echo "unknown bench $bench" >&2; exit 1 ;;
  esac
  for system in $SYSTEMS; do
    flags=""; each=2                                    # GPUs per program
    case $system in
      qwen3)          planner=$MODEL; worker=$MODEL; each=1 ;;
      swarm)          need SWARM; planner=$SWARM; worker=$MODEL ;;
      ours)           trained; planner=$OURS/planner; worker=$OURS/worker ;;
      ours_planner)   trained; planner=$OURS/planner; worker=$MODEL ;;
      ours_worker)    trained; need SWARM; planner=$SWARM; worker=$OURS/worker ;;
      *) echo "unknown system $system" >&2; exit 1 ;;
    esac
    [ ! -e "$planner/lora.json" ] || flags="--planner-base $SWARM"
    [ "$COUNT" -ge "$each" ] || each=1
    slots=$(echo "$GPUS" | tr ',' '\n' | paste -d, $(yes - | head -n $each) | awk -F, -v n=$each 'NF == n && $n != ""')
    programs=$(echo "$slots" | wc -l)
    for mode in $MODES; do
      out="$RESULTS/${bench}_${system}_${mode}"
      [ ! -e "$out/result.json" ] || { same_protocol "$out/result.json"; continue; }
      [ "$bench $mode" = "browsecomp_rest control" ] && continue
      [ "$SEARCH" != bailian ] || broker_start "$RESULTS/bailian.log" "$RESULTS/bailian_usage_$(date -u +%Y%m%d-%H%M%S)_$$.json" || exit 75
      echo "[$(date -u +%FT%TZ)] $bench $system $mode"
      evaluate() {                                      # <gpus> <log> <more arguments>, always with &: the program takes the place of its shell
        local gpus=$1 log=$2 turns=""; shift 2
        [ "$system" = qwen3 ] || { place "$gpus"; turns=$PLACE; }
        exec env CUDA_VISIBLE_DEVICES="$gpus" $PY $EVALUATE $data --planner-model "$planner" --worker-model "$worker" \
          --aggregator-model "$MODEL" --mode "$mode" --cache "$CACHE" --judge deepseek --out "$out" --device "$DEVICE" \
          $turns $flags "$@" $EXTRA >> "$log" 2>&1
      }
      if [ "$programs" -le 1 ]; then
        evaluate "$slots" "$out.out" & RUNNING=$!
        wait "$RUNNING"; status=$?
      else                                              # small batches, taken one by one by whichever program is free
        rm -f "$out"/parts/*.claim
        RUNNING=""; status=0; n=0
        for slot in $slots; do
          evaluate "$slot" "$out.$n.out" --share --batch 8 & RUNNING="$RUNNING $!"
          n=$((n + 1))
        done
        for p in $RUNNING; do
          wait "$p"; s=$?
          [ $s = 0 ] || [ $status = 75 ] || status=$s
        done
        if [ $status = 0 ]; then
          evaluate "" "$out.out" --collect --batch 8 & RUNNING=$!
          wait "$RUNNING"; status=$?
        else
          tail -n 3 "$out".[0-9]*.out > "$out.out"
        fi
      fi
      RUNNING=""
      [ $status = 0 ] || { echo "FAILED: $out.out ends with"; tail -n 3 "$out.out"; } >&2
      [ $status != 75 ] || exit 75                      # a web service refuses or the limit of requests is reached
    done
  done
done
$PY scripts/collect_results.py "$RESULTS"
