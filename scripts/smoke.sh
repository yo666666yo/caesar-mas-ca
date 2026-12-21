#!/usr/bin/env bash
# End-to-end check on the real models, offline (no API key needed), about half an hour on one A100.
# Run it before the first real run. It goes through: a few rounds of generation, the credit forward passes, two clipped updates
# with a state save in between, then three small evaluations of the result (plan, no-decomposition control, pruning by start
# reading) on four BrowseComp-Plus test questions with the string-rule judge. scripts/run_main.sh runs it for you.
#   WIDESEEK=... MODEL=... BCP=... INDEX=... bash scripts/smoke.sh <gpu>          EXTRA: more settings, e.g. "--set gen_tokens=60000"
# DEVICE=cpu runs the same steps without a GPU (only sensible with tiny models).
echo "The Planner is now SearchSwarm-30B-A3B. Its training is being connected; in this commit only scripts/run_baselines.sh works." >&2
exit 1
set -eu
. "$(dirname "$0")/env.sh"
need WIDESEEK MODEL BCP INDEX
GPU=${1:-0}
DEVICE=${DEVICE:-cuda}
EXTRA=${EXTRA:-}
OUT=$RUNS/smoke
rm -rf "$OUT" "$RESULTS/smoke_plan" "$RESULTS/smoke_control" "$RESULTS/smoke_prune"
mkdir -p "$RUNS" "$RESULTS"
cd "$ROOT"
CUDA_VISIBLE_DEVICES=$GPU $PY -m rolemas.train --planner-model "$WIDESEEK" --worker-model "$MODEL" \
  --out "$OUT" --seed 1 --device "$DEVICE" \
  --train-kind bcp --train-data "$BCP" --search bm25 --index "$INDEX" --offload --train-limit 16 --no-dev $EXTRA \
  --set updates=2 --set questions_per_update=2 --set plans_per_question=2 --set rounds=4 \
  --set warmup_updates=0 --set beta_warmup=0 --set drift_min_count=4 --set save_every=1
$PY - "$OUT" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1] + "/log.jsonl")]
assert len(rows) == 2, len(rows)
for r in rows:
    assert sorted(r["update_info"]) == ["planner", "worker"], r["update_info"]
    assert not any("failed" in u for u in r["update_info"].values()), r["update_info"]
credits = [r["credit"] for r in rows]
ended = sum(sum(c["ended"].values()) for c in credits)
malformed = sum(c["malformed"] for c in credits) / ended
later = sum(c["rounds"]["max"] > 1 for c in credits)
uses = max(c["uses"] for c in credits)
if malformed > 0.3:
    print("NOTE: {:.0%} of the trajectories ended with a reply that is neither DONE nor numbered lines.".format(malformed))
if later and uses < 0.2:
    print("NOTE: only {:.0%} of the lines after round 1 carry '(uses report r.k)'; early reports will be underrated.".format(uses))
if malformed > 0.3 or (later and uses < 0.2):
    print("      Please report these numbers and a few replies from samples.jsonl.")
c = credits[-1]
print("train ok: score {:.3f} (after the first round {:.3f}), {:.1f} rounds, beta {:.2f}, reports {}, {:.0f} s/update, {} GB".format(
    c["score_mean"], c["first_score_mean"], c["rounds"]["mean"], c["beta"], c["status"], rows[-1]["sec_total"], rows[-1]["max_mem_gb"]))
PYEOF
EVAL="--device $DEVICE --bench bcp --data $BCP --search bm25 --index $INDEX --judge none --limit 4 $EXTRA --set rounds=4"
TEAM="--planner-model $OUT/final_model/planner --worker-model $OUT/final_model/worker --aggregator-model $MODEL"
CUDA_VISIBLE_DEVICES=$GPU $PY -m rolemas.evaluate $EVAL $TEAM --out "$RESULTS/smoke_plan" > "$RESULTS/smoke_plan.out" 2>&1
CUDA_VISIBLE_DEVICES=$GPU $PY -m rolemas.evaluate $EVAL $TEAM --mode control --out "$RESULTS/smoke_control" \
  > "$RESULTS/smoke_control.out" 2>&1
CUDA_VISIBLE_DEVICES=$GPU $PY -m rolemas.evaluate $EVAL $TEAM --prune-threshold 0.0 --out "$RESULTS/smoke_prune" \
  > "$RESULTS/smoke_prune.out" 2>&1
for name in plan control prune; do
  $PY -c "import json,sys; r=json.load(open(sys.argv[1])); print('eval ok:', sys.argv[2], 'accuracy', r['greedy_accuracy'], 'workers/question', r['greedy_cost']['workers_run_per_question'])" \
    "$RESULTS/smoke_$name/result.json" "$name"
done
echo "smoke test passed"
