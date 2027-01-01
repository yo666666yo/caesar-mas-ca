# r5 的启动命令与环境变量

本页记录原实验。运行脚本会用到两张 GPU 和付费服务。只核对代码或轨迹，运行 `python3 -B check_handoff.py` 即可。

## 原作业入口

[launch.txt](bailian-v2/launch.txt) 是提交命令的单行文本。下列展开版使用 `/srv/rolemas/share` 代替原共享盘路径。历史 tar 的摘要仅用于识别原作业，不能用来校验本次交接的 ZIP。

```bash
bash -ceu '
  set +x
  umask 077
  D=$(mktemp -d /tmp/rolemas24.XXXXXXXX)
  cd "$D"
  cp /srv/rolemas/share/rolemas-v2-c7e140ee8231.tar bundle.tar
  echo "c7e140ee82318e3a9103103c3ba138080e5b3252b7dfdd4637e9d99d3f898e87  bundle.tar" | sha256sum -c -
  tar --no-same-owner -xf bundle.tar
  export RM_NGPU=2
  exec bash ./launch.sh
'
```

[launch.sh](bailian-v2/launch.sh) 启动 [job.py](bailian-v2/job.py)，由它调用 [prepare.sh](bailian-v2/prepare.sh)、创建本地 Broker，再执行 [evaluate.sh](bailian-v2/evaluate.sh)。原作业先解包基础提交，在临时仓库应用一次补丁并验证 Git 树。交接包中的 `rolemas/` 已是应用补丁后的内容。

**r5 从 r4 续跑。** 它恢复了 91 段快照并保留已完成的 GAIA × Qwen3 结果，随后继续其余三组。两组 SearchSwarm 都来自 r5。原启动器依赖专用共享盘、历史快照、离线依赖包和凭据投递流程，这些不随源码转交。请勿将本包直接当作 `bundle.tar`，也不要在已打补丁的目录再次执行 `evaluate.sh`。

## 双卡正式评测命令

以下是原作业已启动 Broker、通过题集与预检验证后的入口。`cards` 在 r5 为 `0,1`。`PY` 在这一步之前是 `python3` 的绝对路径。

```bash
cd "$ROLEMAS_LOCAL_DIR/repo"
source "$ROLEMAS_LOCAL_DIR/qa/paths.sh"
export MODEL=../models/Qwen3-4B-Instruct-2507 SWARM=../models/SearchSwarm-30B-A3B
export RESULTS="$RM_HOME/private/results" CACHE="$RM_HOME/private/websearch_cache"
export PYTHONPATH="$ROLEMAS_LOCAL_DIR/deps:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$ROLEMAS_LOCAL_DIR/hf"
export DEEPSEEK_API_KEY=local-broker SEARCH=deepseek MAX_REQUESTS=0
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cards=$(seq -s, 0 "$((RM_NGPU-1))")
PY="$PY $RM_HOME/bridge.py" bash scripts/run_baselines.sh "$cards" 2>&1 | tee -a "$RM_HOME/private/baselines.log"
```

`local-broker` 是 [bridge.py](bailian-v2/bridge.py) 校验的固定占位字符串，不能填入真实密钥。原作业由父进程在内存中持有凭据，Worker 只连接 `RM_SOCKET`。`SEARCH=deepseek` 是原框架的接口名。`bridge.py` 替换工具类为 `Enhanced` 并附加 `--numbered-web-v2 --judge-url "$RM_JUDGE" --judge-model deepseek-v4-pro`。仅运行仓库里的 `run_baselines.sh` 会缺少这层适配。

## 其余变量和实际参数

| 设置位置 | 变量与值 |
|---|---|
| 提交及 `launch.sh` | `RM_NGPU=2`，`RM_HOME` 为临时解包目录，`ROLEMAS_LOCAL_DIR=$RM_HOME/stage`，`ROLEMAS_PUBLIC_DIR=/srv/rolemas/share`，`RM_STORE=$ROLEMAS_PUBLIC_DIR/bailian-24-c63a-v2-r5` |
| 运行时 | `PY=$(command -v python3)`，`PYTHONUNBUFFERED=1`，`PYTHONNOUSERSITE=1`，`PYTHONDONTWRITEBYTECODE=1`，`PIP_DISABLE_PIP_VERSION_CHECK=1`，`HF_HUB_DISABLE_TELEMETRY=1`。启动父进程时 `PYTHONPATH=$RM_HOME/secure` |
| `prepare.sh` 子进程 | `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`，`HF_HUB_DISABLE_XET=1`，`HF_ENDPOINT` 默认 `https://hf-mirror.com`，`PYTHONPATH=$ROLEMAS_LOCAL_DIR/repo:$ROLEMAS_LOCAL_DIR/deps`。离线安装时 `PIP_CONFIG_FILE=/dev/null` |
| `qa/paths.sh` | `GAIA=$ROLEMAS_LOCAL_DIR/qa/gaia/metadata.parquet`，`BC_CSV=$ROLEMAS_LOCAL_DIR/qa/browse_comp_test_set.csv`，`BCP=$ROLEMAS_LOCAL_DIR/qa/browsecomp-plus`，`INDEX=$ROLEMAS_LOCAL_DIR/qa/bm25_index`。`MODEL`、`SWARM`、`CACHE` 被上面的正式评测配置覆盖 |
| `job.py` | `RM_SOCKET=$RM_HOME/service.sock`，`RM_JUDGE=https://<百炼工作空间 ID>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`，工作空间 ID 已隐去 |
| `scripts/env.sh` | `ROOT` 为仓库根目录，`RUNS` 默认 `$ROOT/runs`，将 `$ROOT` 前置到 `PYTHONPATH`。`OMP_NUM_THREADS` 沿用 4 |
| `run_baselines.sh` 和 `run_eval.sh` | `SYSTEMS="qwen3 swarm"`，`BENCHES="gaia browsecomp"`，`MODES=decompose`，`DEVICE=cuda`，`EXTRA="--max-requests 0"`。0 表示不限制请求总数 |

- **Qwen3** 使用两个单卡进程，分别设 `CUDA_VISIBLE_DEVICES=0` 和 `1`，每个传入 `--share --batch 8`，最后以 `--collect --batch 8` 汇总。
- **SearchSwarm** 使用一个双卡进程，`CUDA_VISIBLE_DEVICES=0,1`，`--planner-device cuda:1`，默认 `--batch 64`。两组的 Worker 和聚合器均为 Qwen3-4B-Instruct-2507。
- **服务与预算** 使用百炼 EnhancedSearch 的 `search_pro`、WebFetch 的 `web_fetch` 和 `deepseek-v4-pro`。缓存命名空间是 `bailian_enhanced_v2`。最多 20 轮，每轮最多 4 个子任务，Worker 最多 19 次工具调用，每次搜索返回前 3 项。详细预算见 [config.py](rolemas/config.py)。
- **题集** 使用 GAIA 验证集无附件 127 题和 BrowseComp 固定 300 题。抽题使用 `--subset-seed 2027` 的默认值，评测命令 `--seed` 默认 0，未手工覆盖。划分索引在 [data/](data/)。
- **环境** 原启动脚本检查 Python 3.11、PyTorch 2.6.0、两张 CUDA 可用且每张显存至少 74,000 MiB 的 GPU。仓库依赖见 [requirements.txt](requirements.txt)。原外层快照和凭据模块另装了 `cryptography 46.0.7`、`cffi 2.0.0`、`pycparser 2.23`、`typing_extensions 4.16.0`。
