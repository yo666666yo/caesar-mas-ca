# 任务：跑完剩下的主实验

这份文档写给负责跑实验的 Codex，照着做就行。写于 2026-12-30，仓库是 `yo666666yo/caesar-mas-ca` 的 `main` 分支。以前发过的 BASELINES 和 HANDOFF 文档都以这一份为准。

> **2027-01-01 更正，先看这里。以前跑出来的评测分数都不能直接用。**
>
> - **搜索有泄漏。** 网上有很多别人公开的评测日志和解密题库，搜题目里的词会直接搜到原题，旁边大多就是答案。2026-12-31 跑的 966 题里，Qwen3 有 928 题、SearchSwarm 有 863 题搜到了原题，**这批分数不能用**。更早的 v1、v2 结果（GAIA 127 题和 BrowseComp 300 题，包括 2026-12-25 那一批）也没有过滤，**都存疑、待查**。这份文档原来说「没有搜索泄漏，可以直接补题」，是错的。
> - **任务 A 先不要跑。** 过滤泄漏的代码在分支 `leak-filter` 上。要不要重跑、用哪套规程，等负责人定。
> - 定了以后，三个团队要用同一份带过滤的代码，GAIA 和 BrowseComp 全部重跑，结果放进新的目录，不和旧结果合并。
> - 任务 B 里的训练不受影响：训练不联网，训练题也和 BrowseComp、GAIA 没有重复。可以先用 `TRAIN_ONLY=1` 只训练，评测等负责人定了再跑。

## 1. 还剩什么

论文主表有三个团队，在 GAIA（127 题）和 BrowseComp（1,266 题）上评测。BrowseComp 分成固定的 300 题和其余 966 题两次跑，最后合成一个数。

| 团队 | GAIA 127 题 | BrowseComp 300 题 | BrowseComp 其余 966 题 |
|---|---|---|---|
| Qwen3-4B（baseline） | 旧结果存疑 | 旧结果存疑 | 跑过，不能用 |
| SearchSwarm-30B（baseline） | 旧结果存疑 | 旧结果存疑 | 跑过，不能用 |
| RoleMAS（我们的方法） | **任务 B** | **任务 B** | **任务 B** |

- **任务 A**：评测两个 baseline。只有推理，要联网，要 DeepSeek key。先不要跑，见上面的更正；下面第 2 到第 4 节是按「只补 966 题」写的，重跑时以负责人给的说明为准。
- **任务 B**：先训练我们的团队，训练完自动接着评测。训练不联网，要 6 张以上 80 GB 的卡，建议 16 张。评测要联网和 key。

两个任务互不依赖。卡够就同时跑，例如 A 用 4 张，B 用其余的；不够就先跑 A，再跑 B。两个都跑完，主表就齐了。

**不要做别的**：不跑消融、不拆解对照、角色互换和其他种子，不跑单测。不要改代码、prompt、超参、题目、模型、搜索服务和判分模型。依赖、路径、下载和提交作业这类环境问题可以自己解决。

## 2. 先找到三样东西

1. **上次的结果目录**，下面叫 `RESULTS`。里面应当有四个文件：`gaia_qwen3_decompose/result.json`、`gaia_swarm_decompose/result.json`、`browsecomp_qwen3_decompose/result.json`、`browsecomp_swarm_decompose/result.json`。如果结果打过包，先解开成这个结构。
2. **上次的搜索缓存目录**，下面叫 `CACHE`，里面是很多 `.json` 和 `.page` 文件。所有团队要共用同一份缓存，这样搜同一个问题看到的是同样的网页。
3. **上次下载模型和数据的目录**，下面写成 `<数据目录>`，里面有 `models/` 和 `paths.sh`。

另外需要一个有余额的 DeepSeek key。key 只放进环境变量，或者放进权限 600 的文件，不要写进代码、日志、命令行参数或提交里。

这几样有找不到的，先问负责人，不要新建一个空目录代替，否则脚本会把已经完成的评测再花钱跑一遍。

## 3. 更新代码

```bash
cd caesar-mas-ca
git status --short            # 应当没有输出；有本地改动先告诉负责人，不要直接覆盖
git pull
pip install -r requirements.txt
```

拉完以后，仓库里应当有 `HANDOFF.md` 和 `rolemas/corpus.py`。

再看一下上次的结果能不能和这份代码跑出来的题合在一起：

```bash
export RESULTS=<上次的结果目录>
grep -l '"protocol"' $RESULTS/*/result.json || echo "可以合并"
```

打印 `可以合并` 才能用这个目录接着补题。如果打印的是文件名，这些结果是用另一套规程跑的，停下来告诉负责人，不要往这个目录里补。只看 `commit.txt` 不够：2026-12-25 那一批写的也是仓库里的提交，但跑的是改过的代码。

## 4. 任务 A：两个 baseline 的 966 题

不用下载新东西，更新完代码就能开始。

```bash
source <数据目录>/paths.sh
export RESULTS=<上次的结果目录> CACHE=<上次的搜索缓存目录>
export DEEPSEEK_KEY_FILE=<权限 600 的文件>            # 或者 export DEEPSEEK_API_KEY=...
nohup bash scripts/run_baselines.sh 0,1,2,3 > baselines_rest.log 2>&1 &      # 不写编号就用全部显卡
```

**开始后马上看 `baselines_rest.log`，开头应当有这两行：**

```text
web requests: ... so far; the rest should need about ..., ... USD; it stops at ...
[时间] browsecomp_rest qwen3 decompose
```

- 第一行是按那 300 题的用量估算的请求数和费用。先确认 DeepSeek 账户余额够。
- 第二行必须是 `browsecomp_rest`。如果是 `gaia` 或者 `browsecomp`，说明 `RESULTS` 指错了，立刻停掉，改对再跑。

用同样多的卡，耗时大约是上次那 300 题的 3.2 倍。最后一行是 `ALL SIX EVALUATIONS ARE FINISHED` 才算跑完。

## 5. 任务 B：训练我们的团队，再评测

### 5.1 下载训练要用的数据

```bash
python scripts/download_assets.py --root <数据目录>
```

已经有的部分会跳过。这次新下载约 170 GB：训练题（很小）、训练时搜索用的 1488 万篇网页和它们的向量、读查询的模型 Qwen3-Embedding-8B。下载完会在本机建成 80 GB 的索引，然后自动删掉其中 152 GB 的原始文件，所以这一步要留出约 250 GB 空间。断了重跑同一条命令。访问不了 huggingface.co 时先 `export HF_ENDPOINT=https://hf-mirror.com`。

最后应当看到 `none of the 1266 questions of BrowseComp is trained on`，并且 `<数据目录>/openresearcher/index/index.json` 存在。

### 5.2 开始

```bash
source <数据目录>/paths.sh                                    # 下载脚本更新过它，要重新读一次
export RESULTS=<上次的结果目录> CACHE=<上次的搜索缓存目录>       # 放在 source 后面
export DEEPSEEK_KEY_FILE=<权限 600 的文件>
export RUNS=<放训练输出的目录>                                  # 要约 900 GB，不设就是仓库里的 runs/
SYSTEMS=ours nohup bash scripts/run_main.sh > main.log 2>&1 &
```

默认用这台机器的全部显卡，只用一部分就写 `run_main.sh 4,5,6,7,8,9,10,11`。它依次做三件事：在这些卡上启动离线搜索服务，训练 90 次更新，关掉搜索服务后用训练好的团队评测 GAIA 和 BrowseComp，最后打印主表。离线搜索不占单独的卡。

- **资源**：6 张以上 80 GB 的卡，建议 16 张；内存合计约 500 GB。少于 6 张时脚本会自动换成另一种训练方式，那样的结果不能用。
- **多台机器**：代码、数据目录和 `RUNS` 放在共享目录，每台机器同时运行同一条命令，前面加上 `NODES=2 NODE_RANK=0`（第二台写 1）和 `MASTER_ADDR=<第一台的主机名>`。
- **显卡机器不能联网**：前面加上 `TRAIN_ONLY=1`，只训练。训练完在能联网、也看得到 `RUNS` 的机器上再运行同一条命令，去掉 `TRAIN_ONLY=1`，它发现训练已经完成，就直接评测。
- **断了**：重新运行同一条命令。训练每 10 次更新存一次档，会从最近的存档接着跑，换卡数也可以；评测从最近做完的一批接着跑。

### 5.3 盯住开头

**训练代码还没有在 GPU 上用真正的权重跑过，只在 CPU 上用小模型验证过流程，所以开头请盯着。** 按顺序看三个地方：

1. `$RUNS/search_node0_gpu*.log`：出现 `ready after ... s, port 8765`，说明离线搜索服务起来了。
2. `$RUNS/rolemas_s1.out`：先出现 `[dev] u=0 accuracy_rule=...`，这是训练前在 64 道监控题上的成绩，要等这些题全部答完才会打印。
3. 同一个文件里出现 `[u0] S=... rounds=... total=...s`，后面跟着几行统计：平均几轮、每个 Worker 几步、显存峰值、剩下的更新大约还要几小时。

**请把第一次更新后的这几行原样发给负责人，然后继续跑，不用等回复。** 只有下面三种情况先停下来问：预计剩余时间超过 5 天；大多数轨迹跑满 20 轮（统计里 `by the round limit` 后面的数占一半以上）；Planner 看不懂格式（`log.jsonl` 第一行的 `credit.malformed` 除以 `credit.ended` 里三个数之和，大于 0.3）。

16 张 A100 上估计要半天到 4 天，没有实测过，以脚本打印的为准。

### 5.4 评测

训练完会自动开始，先打印一行请求数和费用的估算（按 SearchSwarm 那一组的用量），再依次出现 `gaia ours decompose`、`browsecomp ours decompose`、`browsecomp_rest ours decompose`。

## 6. 停下来了怎么办

先看日志结尾，处理完原因以后重新运行同一条命令。不要删除 `RESULTS`、`CACHE` 和 `RUNS`。

| 看到的信息 | 怎么办 |
|---|---|
| `the limit of ... web requests is reached` | 请求数到了脚本自己设的上限。把日志结尾发给负责人，确认预算后加上 `MAX_REQUESTS=<更大的数>` 再跑 |
| `the account has no balance left` | 请人给 DeepSeek 充值，然后重跑 |
| `it does not accept the key` / `wrong key` | 检查 key |
| `... requests in a row failed` / `did not answer`（评测时） | 网络问题，恢复后重跑 |
| `has only told us to wait for ... minutes`（判分时） | 判分一直被限流。过一会儿重跑同一条命令，已经判过的不会重新付费 |
| `the search engine did not start` 或 `the search engine at 127.0.0.1:... does not answer`（训练时） | 看 `$RUNS/search_*.log` 的结尾。端口被占就加 `SEARCH_PORT=8766`；显存不够多半是卡上有别的程序 |
| `out of memory, continuing with gen_tokens = ...` | 不用管，程序已经自己调小了 |
| 训练时 `CUDA out of memory` 退出 | 加上 `EXTRA="--set gen_tokens=120000 --set planner_gen_tokens=60000 --set train_tokens=8192"` 重跑。这三个数只影响显存和速度，不影响结果 |
| `... was begun with other settings ... cannot be continued` | `RUNS` 里有旧版代码留下的 `rolemas_s1`。把它改名放到一边，再重跑 |
| `$RUNS/rolemas_s1/stopped.json` 出现 | 连续三次更新数值异常。把这个文件和 `log.jsonl` 发给负责人 |
| `... holds batches that were made with other settings` | 代码或设置中途被改过，先弄清楚改了什么，不要直接删 |
| 其他报错 | 把对应日志的最后 50 行发给负责人，不要自己改算法绕过去 |

训练一开始就报错、需要反复试的时候，可以用 `bash scripts/smoke.sh`。它和正式训练走同样的路，只做两次很小的更新，全程离线。训练能正常开始就不用跑它。

## 7. 跑完交回什么

1. 最后的主表：`python scripts/collect_results.py $RESULTS`。三行的 `G-all` 和 `BC` 两列都不是 `--`，才算齐了。
2. 整个 `RESULTS` 目录：每次评测的 `result.json`、`per_question.json`、完整轨迹 `*_greedy.jsonl`，以及 `commit.txt`。
3. 训练目录 `$RUNS/rolemas_s1/` 里的 `config.json`、`log.jsonl`、`dev.jsonl`、`samples.jsonl`，还有 `$RUNS/rolemas_s1.out` 和 `$RUNS/search_*.log`。
4. 中途停过几次、什么原因、改过哪些参数。

训练好的权重 `$RUNS/rolemas_s1/final_model/`（约 70 GB）和 `CACHE` 留在服务器上，不要删，后面还要用。

BrowseComp 的题目和答案按官方要求不能以明文公开。`RESULTS` 里有解密后的内容，只能私下传，不要提交到 GitHub，也不要贴到公开的地方。
