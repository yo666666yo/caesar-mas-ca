#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077
ulimit -c 0
export RM_HOME="$(cd "$(dirname "$0")" && pwd)"
export ROLEMAS_LOCAL_DIR="$RM_HOME/stage"
export ROLEMAS_PUBLIC_DIR=/srv/rolemas/share
export RM_STORE="$ROLEMAS_PUBLIC_DIR/bailian-24-c63a-v2-r5"
[[ "$RM_NGPU" = 2 && ! -L "$RM_STORE" && ! -f "$RM_STORE/results-v2.rma" ]] || { echo "Refusing to overwrite a completed run or change GPU topology"; exit 2; }
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HUB_DISABLE_TELEMETRY=1
unset DEEPSEEK_API_KEY DEEPSEEK_KEY_FILE TAVILY_API_KEY TAVILY_KEY_FILE DASHSCOPE_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN
unset EXTRA BENCHES SYSTEMS DEVICE SEARCH MODES PYTHONPATH PYTHONOPTIMIZE ROLEMAS_QA_DIR ROLEMAS_QWEN_DIR ROLEMAS_SWARM_DIR
cd "$RM_HOME"
# The Primus share supports exclusive mkdir but not flock. Give each submission
# its own immutable namespace and never reuse a partial or completed directory.
mkdir -p "$ROLEMAS_LOCAL_DIR"
if ! mkdir -m 700 "$RM_STORE"; then
    echo "Could not reserve a new run directory. Existing runs are untouched."
    exit 2
fi
mkdir -m 700 "$RM_STORE/inbox"
echo "RM-LAUNCH numbered-web-v2 c63a836 $(date -u +%FT%TZ)"
df -h /tmp
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
export PY="$(command -v python3)"
"$PY" - <<'PY'
import sys, torch, os
print("ENV",sys.executable,sys.version.split()[0],torch.__version__,torch.version.cuda)
assert sys.version_info[:2]==(3,11) and torch.__version__.split("+")[0]=="2.6.0"
assert torch.cuda.is_available() and torch.cuda.device_count() == int(os.environ["RM_NGPU"])
for i in range(torch.cuda.device_count()):
    assert torch.cuda.get_device_properties(i).total_memory >= 74000 * (2**20)
PY
"$PY" -m pip --isolated install --disable-pip-version-check --no-index --no-deps --target "$RM_HOME/secure" "$RM_HOME"/wheels/*.whl
export PYTHONPATH="$RM_HOME/secure"
exec "$PY" -u "$RM_HOME/job.py"
