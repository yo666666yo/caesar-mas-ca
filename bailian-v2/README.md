# v2 评测规程，和它用的百炼服务

主表里两个 baseline 的成绩（2026-12-25 的 r5 作业）是用这一套跑的，结果文件里写着 `"protocol": "numbered-web-v2"`。**baseline 剩下的题和以后评测我们的方法都要用它**，`scripts/` 里的评测脚本已经默认走 v2。更早的规程（v1）是 `SEARCH=deepseek`，两种规程的结果不能放进同一张表，脚本会拒绝混用。

## v2 和 v1 差在哪里

| | v1 | v2 |
|---|---|---|
| Planner 写计划 | 随便写，写得不合格式就按结束处理 | 生成时逐 token 限制，只能写出编号行或 `DONE`（`rolemas/plan_format.py`） |
| 一轮下来没有新发现 | 照常进入下一轮 | 告诉 Planner 没有新发现；连续两轮没有，或者重复派了做过的任务，就另开一段对话让它选 `DONE` 或 `MORE` 加新计划（`rolemas/team.py: progress_note, stalled, review_messages`） |
| Worker 看到的搜索结果 | 用网址标记 | 用 `[1]`、`[2]` 编号，写 `<open>2</open>` 打开；编号在一个 Worker 的多次搜索之间不变（`number_hits`） |
| Worker 的提示词 | — | 多了一段怎么用编号、怎么写引文 |
| 搜索、打开网页 | DeepSeek 的 Search 和 Fetch | 百炼的 EnhancedSearch（`search_pro`）和 WebFetch（`web_fetch`）；网页打不开时退回同一条搜索结果的摘要 |
| 判分 | DeepSeek 官网的 `deepseek-v4-pro` | 百炼上的 `deepseek-v4-pro`，判分的 prompt 不变 |

轮数、每轮 Worker 数、步数、长度上限和 Aggregator 都没有变。

## 怎么跑

1. 把百炼的 API key 存到 `~/.rolemas/bailian_key`，工作空间 ID（`ws-` 开头）存到 `~/.rolemas/bailian_workspace`，权限都设成 600。放在别处就设 `BAILIAN_KEY_FILE` 和 `BAILIAN_WORKSPACE_FILE`。
2. 像以前一样用 `scripts/`。例如补两个 baseline 的 966 题，先把 r5 的四个结果目录（`gaia_qwen3_decompose`、`gaia_swarm_decompose`、`browsecomp_qwen3_decompose`、`browsecomp_swarm_decompose`）放进 `$RESULTS`，脚本会跳过它们：

```bash
source <数据目录>/paths.sh
export RESULTS=<放着 r5 结果的目录> CACHE=<搜索缓存目录>
nohup bash scripts/run_baselines.sh 0,1,2,3 > baselines.log 2>&1 &
```

   评测我们训练好的团队是 `SYSTEMS=ours OURS=<runs/rolemas_s1/final_model> MODES=decompose bash scripts/run_eval.sh`，同样默认 v2。

脚本会自己启动 `serve.py`，评测结束或者脚本被停掉时一起关掉。只有 `serve.py` 读得到 key，评测程序通过本机的一个 socket 找它，手里只有占位串 `local-broker`。每次启动的请求数记在 `$RESULTS/bailian_usage_*.json`，把各个文件加起来就是总量；日志在 `$RESULTS/bailian.log`。

**自己写排队脚本的**，先起一个 `serve.py` 给所有程序共用，再把 `python -m rolemas.evaluate` 换成 `python bailian-v2/bridge.py -m rolemas.evaluate`，其余参数不变（`--search` 和 `--judge` 仍写 `deepseek`，由 bridge 换成百炼）：

```bash
python bailian-v2/serve.py --dir /tmp/bailian > bailian.log 2>&1 &          # 等到 /tmp/bailian/judge 这个文件出现
export RM_SOCKET=/tmp/bailian/service.sock RM_JUDGE=$(cat /tmp/bailian/judge) DEEPSEEK_API_KEY=local-broker
python bailian-v2/bridge.py -m rolemas.evaluate --bench browsecomp --data $BC_CSV --rest --search deepseek --judge deepseek ...
```

`serve.py` 停掉时，要先停评测程序：它们连不上服务，会把网页都当成打不开。设好这三个变量以后，`scripts/` 也会用这一个，不再另起。

注意：

- `$CACHE` 所在的磁盘要支持文件锁（`flock`）。缓存和 v1 的互不相通，放在同一个目录里也不会混。
- `serve.py` 自己限速：搜索和打开网页各最多每秒 5 次、同时 10 个，被限流时会再放慢。这是 r5 的设置。
- v2 只支持 greedy，不能加 `--samples`、`--planner-thinking` 和 `--planner-max-new`。
- `--mode control`（不拆解对照）还没有用 v2 跑过。对照里每一轮派的都是同一句话，v2 会把它当成重复任务，一轮没有新发现就去问 Planner 要不要停。
- **训练还是 v1 的格式**：训练时 Worker 看到的搜索结果用网址标记，Planner 不受格式限制。

## 哪些文件是原样的

`bridge.py`、`broker.py`、`gateway.py`、`enhanced_web.py`、`fetch_status.py` 是 r5 实际用的文件，没有改过，现在的评测也用它们。`serve.py` 是新加的，代替 r5 的 `job.py`：不要共享盘、加密信封和快照，也不检查 Python、torch 的版本和卡数。

`job.py`、`launch.sh`、`launch.txt`、`prepare.sh`、`evaluate.sh`、`pilot.py`、`resume.py`、`snapshots.py`、`verify.py`、`gates.py`、`rolemas.patch`、`source.tree`、`handoff.json` 和 [RUN.md](RUN.md) 是原作业的记录，不用运行（`gates.py` 里的 `inspect_trace` 可以拿来检查一条轨迹的格式）。RUN.md 写的是交接包里的路径。包里的三条示例轨迹含题目和参考答案，没有放进仓库。

仓库历史里的提交 `565463b` 就是 r5 的代码，它的树是 `d1ed1296f3442ff5d81f030cbe59eb7f8f59b23d`，和作业记录的一致。合并以后用同样的假搜索服务和同样的模型对比过：GAIA 和 BrowseComp 各两组，轨迹、得分和统计逐字相同。
