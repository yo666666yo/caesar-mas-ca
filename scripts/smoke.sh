#!/usr/bin/env bash
# End-to-end check on the real model, offline (no API key needed), about 15 minutes on one A100.
# Run it before the first real run. It goes through: generation, the credit forward passes, sibling swaps, two
# clipped updates with a state save in between, then three small evaluations of the result (plan, no-decomposition
# control, pruning by start reading) on four BrowseComp-Plus test questions with the string-rule judge.
#   MODEL=... BCP=... INDEX=... bash scripts/smoke.sh <gpu>
set -eu
. "$(dirname "$0")/env.sh"
need MODEL BCP INDEX
GPU=${1:-0}
OUT=$RUNS/smoke
rm -rf "$OUT" "$RESULTS/smoke_plan" "$RESULTS/smoke_control" "$RESULTS/smoke_prune"
mkdir -p "$RUNS" "$RESULTS"
cd "$ROOT"
CUDA_VISIBLE_DEVICES=$GPU $PY -m caesar.train --model "$MODEL" --out "$OUT" --seed 1 \
  --train-kind bcp --train-data "$BCP" --search bm25 --index "$INDEX" --offload --train-limit 16 --no-dev \
  --set updates=2 --set questions_per_update=2 --set plans_per_question=4 --set n_swaps=8 \
  --set warmup_updates=0 --set beta_warmup=0 --set drift_min_count=4 --set save_every=1
$PY - "$OUT" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1] + "/log.jsonl")]
assert len(rows) == 2, len(rows)
for r in rows:
    assert "skipped" not in r["update_info"], r["update_info"]
c = rows[-1]["credit"]
print("train ok: score {:.3f}, beta {:.2f}, canonical plans {:.2f}, swap accept {:.2f}, reports {}, {:.0f} s/update, {} GB".format(
    c["score_mean"], c["beta"], c["plan_canonical"], c["swap"]["accept_rate"], c["status"], rows[-1]["sec_total"], rows[-1]["max_mem_gb"]))
PYEOF
EVAL="--bench bcp --data $BCP --search bm25 --index $INDEX --judge none --limit 4"
CUDA_VISIBLE_DEVICES=$GPU $PY -m caesar.evaluate $EVAL --planner-model "$OUT/final_model" --worker-model "$MODEL" \
  --out "$RESULTS/smoke_plan" > "$RESULTS/smoke_plan.out" 2>&1
CUDA_VISIBLE_DEVICES=$GPU $PY -m caesar.evaluate $EVAL --planner-model "$OUT/final_model" --worker-model "$MODEL" \
  --mode control --out "$RESULTS/smoke_control" > "$RESULTS/smoke_control.out" 2>&1
CUDA_VISIBLE_DEVICES=$GPU $PY -m caesar.evaluate $EVAL --planner-model "$OUT/final_model" \
  --prune-threshold 0.0 --out "$RESULTS/smoke_prune" > "$RESULTS/smoke_prune.out" 2>&1
for name in plan control prune; do
  $PY -c "import json,sys; r=json.load(open(sys.argv[1])); print('eval ok:', sys.argv[2], 'accuracy', r['greedy_accuracy'], 'workers/question', r['greedy_cost']['workers_run_per_question'])" \
    "$RESULTS/smoke_$name/result.json" "$name"
done
echo "smoke test passed"
