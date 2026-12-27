#!/usr/bin/env bash
# End-to-end check on the real models and the real search engine, offline (no API key needed). Optional; the main experiment does not
# need it. It trains as scripts/run_train.sh does, on the same GPUs, but two small updates only, with a state save in between: a few
# rounds of generation, the credit forward passes, the clipped updates. Then three small evaluations of the result (plan, control without
# decomposition, pruning by the expected score of a report) on four of the questions that are not trained on, with the string rule.
#   SWARM=... MODEL=... TRAIN=... INDEX=... EMBEDDER=... bash scripts/smoke.sh [<gpus>]          EXTRA: more settings
# DEVICE=cpu runs the same steps without a GPU (only sensible with tiny models and a tiny index).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"
need SWARM MODEL TRAIN INDEX EMBEDDER
DEVICE=${DEVICE:-cuda}
gpus "${1:-}"
EXTRA=${EXTRA:-}
OUT=$RUNS/smoke_s1
rm -rf "$OUT" "$OUT.out" "$RESULTS/smoke_plan" "$RESULTS/smoke_control" "$RESULTS/smoke_prune"
mkdir -p "$RUNS" "$RESULTS"
cd "$ROOT"
NAME=smoke EXTRA="--train-limit 16 --no-dev $EXTRA --set updates=2 --set questions_per_update=2 --set plans_per_question=2 --set rounds=4
  --set warmup_updates=0 --set beta_warmup=0 --set drift_min_count=4 --set save_every=1" bash "$HERE/run_train.sh" "$GPUS" 1
[ -e "$OUT/done.json" ] || { echo "the training failed; the end of $OUT.out:"; tail -n 30 "$OUT.out"; exit 1; }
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
if malformed > 0.3:
    print("NOTE: {:.0%} of the trajectories ended with a reply that is neither DONE nor numbered lines.".format(malformed))
    print("      Please report this number and a few replies from samples.jsonl.")
c = credits[-1]
print("train ok: score {:.3f} (after the first round {:.3f}), {:.1f} rounds, beta {:.2f}, reports {}, {:.0f} s/update, {} GB".format(
    c["score_mean"], c["first_score_mean"], c["rounds"]["mean"], c["beta"], c["status"], rows[-1]["sec_total"], rows[-1]["max_mem_gb"]))
PYEOF
engine_start "$RUNS/search_smoke.log"
TWO=$(echo "$GPUS" | cut -d, -f1-2); place "$TWO"          # the first GPUs: the search engine is on the others if there are enough
EVAL="--device $DEVICE $PLACE --planner-base $SWARM --bench jsonl --data $TRAIN/monitor.jsonl $ENGINE_FLAGS --judge none --limit 4 $EXTRA --set rounds=4"
TEAM="--planner-model $OUT/final_model/planner --worker-model $OUT/final_model/worker --aggregator-model $MODEL"
for name in plan control prune; do
  more=""
  [ $name != control ] || more="--mode control"
  [ $name != prune ] || more="--prune-threshold 0.0"
  CUDA_VISIBLE_DEVICES=$TWO $PY -m rolemas.evaluate $EVAL $TEAM $more --out "$RESULTS/smoke_$name" > "$RESULTS/smoke_$name.out" 2>&1 ||
    { tail -n 20 "$RESULTS/smoke_$name.out"; exit 1; }
  $PY -c "import json,sys; r=json.load(open(sys.argv[1])); print('eval ok:', sys.argv[2], 'accuracy', r['greedy_accuracy'], 'workers/question', r['greedy_cost']['workers_run_per_question'])" \
    "$RESULTS/smoke_$name/result.json" "$name"
done
echo "smoke test passed"
