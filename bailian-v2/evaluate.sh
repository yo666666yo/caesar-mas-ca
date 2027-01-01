#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077
cd "$ROLEMAS_LOCAL_DIR/repo"
source "$ROLEMAS_LOCAL_DIR/qa/paths.sh"
export MODEL=../models/Qwen3-4B-Instruct-2507 SWARM=../models/SearchSwarm-30B-A3B
export RESULTS="$RM_HOME/private/results" CACHE="$RM_HOME/private/websearch_cache"
export PYTHONPATH="$ROLEMAS_LOCAL_DIR/deps:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$ROLEMAS_LOCAL_DIR/hf"
export DEEPSEEK_API_KEY=local-broker SEARCH=deepseek MAX_REQUESTS=0
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$RESULTS" "$CACHE"
rev=c63a836b7df3e5364acac50ea5de79d764979f85
[[ $(git rev-parse HEAD) == "$rev" ]] && git diff --quiet HEAD -- || exit 2
git apply --check --index "$RM_HOME/rolemas.patch"
git apply --index "$RM_HOME/rolemas.patch"
git diff --check --cached
check_source() {
    [[ $(git rev-parse HEAD) == "$rev" && $(git write-tree) == "$(cat "$RM_HOME/source.tree")" ]] && git diff --quiet -- || exit 2
}
check_source
echo "V2-TREE $(git write-tree)"
"$PY" "$RM_HOME/verify.py" --cohort
"$PY" -u "$RM_HOME/pilot.py"
"$PY" "$RM_HOME/verify.py" --gate
check_source
cards=$(seq -s, 0 "$((RM_NGPU-1))")
echo "RUNNING RoleMAS $cards | EnhancedSearch WebFetch deepseek-v4-pro | MAX_REQUESTS=$MAX_REQUESTS"
PY="$PY $RM_HOME/bridge.py" bash scripts/run_baselines.sh "$cards" 2>&1 | tee -a "$RM_HOME/private/baselines.log"
"$PY" "$RM_HOME/verify.py" "$rev" | tee "$RM_HOME/private/verification.log"
check_source
