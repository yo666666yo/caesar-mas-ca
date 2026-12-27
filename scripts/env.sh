# Sourced by the other scripts. Paths come from the environment; nothing here is secret.
#   MODEL     Qwen3-4B-Instruct-2507: the Workers start from it, and it is the frozen Aggregator of every team
#   SWARM     SearchSwarm-30B-A3B: the Planner starts from it
#   TRAIN     the training questions: train.jsonl, and monitor.jsonl, which is only looked at (OpenResearcher)
#   INDEX     index of the offline search engine that the training searches (built by scripts/download_assets.py)
#   EMBEDDER  Qwen3-Embedding-8B: it reads the queries of that engine
#   RUNS      output directory of training runs            (default: ./runs)
#   RESULTS   output directory of evaluations              (default: ./results)
#   PY        python                                       (default: python)
# Key (evaluation only): DeepSeek searches the web and grades the answers. Either export DEEPSEEK_API_KEY yourself, or point
# DEEPSEEK_KEY_FILE at a file with mode 600; it is read into the environment here and never echoed or logged. The same with
# TAVILY_API_KEY / TAVILY_KEY_FILE, which is only needed with SEARCH=tavily.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-python}
RUNS=${RUNS:-$ROOT/runs}
RESULTS=${RESULTS:-$ROOT/results}
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
if [ -z "${TAVILY_API_KEY:-}" ] && [ -n "${TAVILY_KEY_FILE:-}" ] && [ -s "$TAVILY_KEY_FILE" ]; then
  export TAVILY_API_KEY=$(cat "$TAVILY_KEY_FILE")
fi
if [ -z "${DEEPSEEK_API_KEY:-}" ] && [ -n "${DEEPSEEK_KEY_FILE:-}" ] && [ -s "$DEEPSEEK_KEY_FILE" ]; then
  export DEEPSEEK_API_KEY=$(cat "$DEEPSEEK_KEY_FILE")
fi
# Which GPUs: a list like 0,1,2,3, or nothing for all GPUs of the machine. GPUS: the list, COUNT: how many.
gpus() {
  GPUS=${1:-${CUDA_VISIBLE_DEVICES:-}}
  GPUS=$(echo "$GPUS" | tr -s ' ,' ',')
  [ -n "$GPUS" ] || GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null | tr -d ' ' | paste -sd, -)
  GPUS=${GPUS:-0}
  COUNT=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
}
# Where the 30B Planner works in one program. One GPU: it takes turns with the Workers and the Aggregator, the ones that wait are in
# CPU memory. Two: it has the second one for itself. Each GPU needs 80 GB.
place() {
  case $1 in *,*) PLACE="--planner-device cuda:1" ;; *) PLACE="--take-turns" ;; esac
  [ "${DEVICE:-cuda}" = cuda ] || PLACE="--take-turns"
}
# The offline search engine (rolemas/corpus.py): one program per machine, on the GPUs of the training that hold the Workers. engine_start
# <log> waits until it is ready and sets ENGINE_FLAGS, the options for rolemas.train and rolemas.evaluate. It stops with the script.
ENGINE=""
engine_start() {
  { [ -n "$ENGINE" ] && kill -0 "$ENGINE" 2> /dev/null; } && return 0
  local port=${SEARCH_PORT:-8765}
  CUDA_VISIBLE_DEVICES=$GPUS $PY -m rolemas.corpus serve --index "$INDEX" --encoder "$EMBEDDER" --port "$port" --device "${DEVICE:-cuda}" \
    --local "$COUNT" --first $((COUNT * ${NODE_RANK:-0})) --size $((COUNT * ${NODES:-1})) --follow >> "$1" 2>&1 &
  ENGINE=$!
  $PY -m rolemas.corpus wait --port "$port" --pid "$ENGINE" || { tail -n 20 "$1" >&2; return 1; }
  ENGINE_FLAGS="--search corpus --index 127.0.0.1:$port"
}
engine_stop() { [ -z "$ENGINE" ] || kill "$ENGINE" 2> /dev/null; ENGINE=""; }
trap engine_stop EXIT
need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "environment variable $v is not set" >&2; exit 1; }; done; }
