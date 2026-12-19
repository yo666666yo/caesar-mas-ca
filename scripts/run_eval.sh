#!/usr/bin/env bash
# The main table: three Planners (Qwen3-4B, WideSeek-R1-4b, ours) with the same Workers and Aggregator, on GAIA and
# on the fixed 300 BrowseComp questions, each in decompose and in control (no-decomposition) mode.
#   MODEL=<Qwen3-4B-Instruct-2507> WIDESEEK=<WideSeek-R1-4b> OURS=<runs/caesar_s1/final_model> \
#   GAIA=<metadata.parquet> BC_CSV=<browse_comp_test_set.csv> BCP=<browsecomp-plus dir> CACHE=<shared cache dir> \
#   bash scripts/run_eval.sh <gpu>
# Keys: TAVILY_API_KEY and DEEPSEEK_API_KEY in the environment (or *_KEY_FILE, see scripts/env.sh).
# Optional: WORKER (model of the Workers and the Aggregator, default $MODEL), SYSTEMS (default "qwen3 wideseek ours"),
#           BENCHES (default "gaia browsecomp"), MODES (default "decompose control"), EXTRA (more arguments).
set -u
. "$(dirname "$0")/env.sh"
need MODEL CACHE TAVILY_API_KEY DEEPSEEK_API_KEY
GPU=${1:-0}
WORKER=${WORKER:-$MODEL}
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
      qwen3)    planner=$MODEL; flags="" ;;
      wideseek) need WIDESEEK; planner=$WIDESEEK; flags=$WIDESEEK_FLAGS ;;
      ours)     need OURS; planner=$OURS; flags="" ;;
      *) echo "unknown system $system" >&2; exit 1 ;;
    esac
    for mode in $MODES; do
      out="$RESULTS/${bench}_${system}_${mode}"
      [ -e "$out/result.json" ] && continue
      echo "[$(date -u +%FT%TZ)] $bench $system $mode"
      CUDA_VISIBLE_DEVICES=$GPU $PY -m caesar.evaluate $data --planner-model "$planner" --worker-model "$WORKER" \
        --mode "$mode" --search tavily --cache "$CACHE" --judge deepseek --out "$out" $flags $EXTRA \
        > "$out.out" 2>&1 || echo "FAILED: see $out.out" >&2
    done
  done
done
$PY scripts/collect_results.py "$RESULTS"
