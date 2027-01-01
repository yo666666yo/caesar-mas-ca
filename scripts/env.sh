# Sourced by the other scripts. Paths come from the environment; nothing here is secret.
#   MODEL     Qwen3-4B-Instruct-2507: the Workers start from it, and it is the frozen Aggregator of every team
#   SWARM     SearchSwarm-30B-A3B: the Planner starts from it
#   TRAIN     the training questions: train.jsonl, and monitor.jsonl, which is only looked at (OpenResearcher)
#   INDEX     index of the offline search engine that the training searches (built by scripts/download_assets.py)
#   EMBEDDER  Qwen3-Embedding-8B: it reads the queries of that engine
#   RUNS      output directory of training runs            (default: ./runs)
#   RESULTS   output directory of evaluations              (default: ./results)
#   PY        python                                       (default: python)
# Keys (evaluation only). SEARCH says which service searches the web:
#   bailian   (default) Alibaba Cloud Model Studio searches the web, reads the pages and grades the answers, with the v2 protocol: the
#             baselines of the main table were run like this (bailian-v2/README.md). Key and workspace id are read from the files
#             BAILIAN_KEY_FILE and BAILIAN_WORKSPACE_FILE (default: ~/.rolemas/bailian_key, ~/.rolemas/bailian_workspace; mode 600).
#   deepseek  the first protocol (v1), with the services of DeepSeek. Either export DEEPSEEK_API_KEY yourself, or point
#             DEEPSEEK_KEY_FILE at a file with mode 600; it is read into the environment here and never echoed or logged.
#   tavily    v1 with Tavily as the search: the same with TAVILY_API_KEY / TAVILY_KEY_FILE; DeepSeek still grades.
# Results of v1 and v2 do not belong into one table.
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
# The services of v2 (bailian-v2/serve.py): one program that holds the key. broker_start <log> <file for the number of requests> waits until
# it is ready. It stops with the script. If RM_SOCKET and RM_JUDGE are set, the one that is running there is used.
export SEARCH=${SEARCH:-bailian}
BROKER=""
broker_start() {
  [ -z "${RM_SOCKET:-}" ] || { need RM_JUDGE; export RM_SOCKET RM_JUDGE DEEPSEEK_API_KEY=local-broker; return 0; }
  BROKER_DIR=$(mktemp -d /tmp/rolemas.XXXXXXXX) || return 1
  $PY "$ROOT/bailian-v2/serve.py" --dir "$BROKER_DIR" --usage "$2" --follow >> "$1" 2>&1 &
  BROKER=$!
  until [ -s "$BROKER_DIR/judge" ]; do
    kill -0 "$BROKER" 2> /dev/null || { tail -n 3 "$1" >&2; return 1; }
    sleep 1
  done
  export RM_SOCKET=$BROKER_DIR/service.sock RM_JUDGE=$(cat "$BROKER_DIR/judge") DEEPSEEK_API_KEY=local-broker
}
broker_stop() { [ -z "$BROKER" ] || { kill "$BROKER"; wait "$BROKER"; rm -rf "$BROKER_DIR"; } 2> /dev/null; BROKER=""; }
trap 'engine_stop; broker_stop' EXIT
# The keys of the evaluation, checked before anything else starts.
need_keys() {
  case $SEARCH in
    bailian)  [ -z "${RM_SOCKET:-}" ] || return 0
              for f in "${BAILIAN_KEY_FILE:-$HOME/.rolemas/bailian_key}" "${BAILIAN_WORKSPACE_FILE:-$HOME/.rolemas/bailian_workspace}"; do
                [ -s "$f" ] || { echo "$f is not there; it is needed for the web search and the grading, see bailian-v2/README.md" >&2; exit 1; }
              done ;;
    deepseek) need DEEPSEEK_API_KEY ;;
    tavily)   need DEEPSEEK_API_KEY TAVILY_API_KEY ;;
    *)        echo "unknown SEARCH=$SEARCH" >&2; exit 1 ;;
  esac
}
need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "environment variable $v is not set" >&2; exit 1; }; done; }
