#!/usr/bin/env bash
# The main table, on GAIA and on the fixed 300 BrowseComp questions, each in decompose and in control mode:
#   qwen3         Planner $MODEL     Workers $MODEL
#   wideseek      Planner $WIDESEEK  Workers $MODEL
#   ours          Planner $OURS      Workers $OURS
# The Aggregator is always played by the model of the Workers. Two more systems separate the roles (Table "roles"):
#   ours_planner  Planner $OURS      Workers $MODEL
#   ours_worker   Planner $MODEL     Workers $OURS
#   MODEL=<Qwen3-4B-Instruct-2507> WIDESEEK=<WideSeek-R1-4b> OURS=<runs/caesar_s1/final_model> \
#   GAIA=<metadata.parquet> BC_CSV=<browse_comp_test_set.csv> BCP=<browsecomp-plus dir> CACHE=<shared cache dir> \
#   bash scripts/run_eval.sh <gpu>
# Keys: TAVILY_API_KEY and DEEPSEEK_API_KEY in the environment (or *_KEY_FILE, see scripts/env.sh).
# Optional: SYSTEMS (default "qwen3 wideseek ours"; add "ours_planner ours_worker" for the role table),
#           BENCHES (default "gaia browsecomp"), MODES (default "decompose control"), EXTRA (more arguments).
set -u
. "$(dirname "$0")/env.sh"
need MODEL CACHE TAVILY_API_KEY DEEPSEEK_API_KEY
GPU=${1:-0}
SYSTEMS=${SYSTEMS:-"qwen3 wideseek ours"}
BENCHES=${BENCHES:-"gaia browsecomp"}
MODES=${MODES:-"decompose control"}
EXTRA=${EXTRA:-}
# WideSeek-R1-4b is a thinking checkpoint (base Qwen/Qwen3-4B): let it think, then read the plan after </think>.
WIDESEEK_FLAGS=${WIDESEEK_FLAGS:-"--planner-thinking --planner-max-new 1024"}
mkdir -p "$RESULTS" "$CACHE"
cd "$ROOT" || exit 1
for bench in $BENCHES; do
  case $bench in
    gaia)       need GAIA; data="--bench gaia --data $GAIA" ;;
    browsecomp) need BC_CSV BCP; data="--bench browsecomp --data $BC_CSV --exclude-train $BCP" ;;
    *) echo "unknown bench $bench" >&2; exit 1 ;;
  esac
  for system in $SYSTEMS; do
    case $system in
      qwen3)        planner=$MODEL; worker=$MODEL; flags="" ;;
      wideseek)     need WIDESEEK; planner=$WIDESEEK; worker=$MODEL; flags=$WIDESEEK_FLAGS ;;
      ours)         need OURS; planner=$OURS; worker=$OURS; flags="" ;;
      ours_planner) need OURS; planner=$OURS; worker=$MODEL; flags="" ;;
      ours_worker)  need OURS; planner=$MODEL; worker=$OURS; flags="" ;;
      *) echo "unknown system $system" >&2; exit 1 ;;
    esac
    for mode in $MODES; do
      out="$RESULTS/${bench}_${system}_${mode}"
      [ -e "$out/result.json" ] && continue
      echo "[$(date -u +%FT%TZ)] $bench $system $mode"
      CUDA_VISIBLE_DEVICES=$GPU $PY -m caesar.evaluate $data --planner-model "$planner" --worker-model "$worker" \
        --mode "$mode" --search tavily --cache "$CACHE" --judge deepseek --out "$out" $flags $EXTRA \
        > "$out.out" 2>&1 || echo "FAILED: see $out.out" >&2
    done
  done
done
$PY scripts/collect_results.py "$RESULTS"
