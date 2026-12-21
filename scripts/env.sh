# Sourced by the other scripts. Paths come from the environment; nothing here is secret.
#   MODEL     Qwen3-4B-Instruct-2507: the Workers start from it, and it is the frozen Aggregator of every team
#   WIDESEEK  WideSeek-R1-4b: the Planner starts from it
#   SWARM     SearchSwarm-30B-A3B: only for the comparison of Planners (planner_check.sh)
#   BCP       BrowseComp-Plus directory (echo_bcp_{train,test}.parquet, corpus/)
#   INDEX     BM25 index directory (built with: python -m rolemas.tools build --corpus $BCP/corpus --out $INDEX)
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
need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "environment variable $v is not set" >&2; exit 1; }; done; }
