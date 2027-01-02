# 任务：跑完剩下的主实验

这份文档写给负责跑实验的 Codex，照着做就行。写于 2027-01-02，仓库是 `yo666666yo/caesar-mas-ca` 的 `main` 分支。以前发过的 BASELINES 和 HANDOFF 文档都以这一份为准。

> **和以前的文档比，变了三件事：**
>
> - **以前跑出来的评测分数都不能用，三个团队全部重新评测。** 网上有很多别人公开的评测日志和解密题库，搜题目里的词会直接搜到原题，旁边大多就是答案。2026-12-31 跑的 966 题里，Qwen3 有 928 题、SearchSwarm 有 863 题搜到了原题，更早的结果也没有过滤。现在的代码会丢掉这些网页。
> - **论文的规程定为 v2**：计划只能是编号行或 DONE，没有新发现时另外问 Planner 要不要继续，Worker 按编号打开搜索结果。评测脚本默认就是它，不用加参数。
> - **训练也改成了 v2**。以前用旧代码开始的训练不能接着跑，脚本会拒绝。

## 1. 还剩什么

论文主表有三个团队，在 GAIA（127 题）和 BrowseComp（1,266 题）上评测。BrowseComp 分成固定的 300 题和其余 966 题两次跑，最后合成一个数。

| 团队 | GAIA 127 题 | BrowseComp 300 题 | BrowseComp 其余 966 题 |
|---|---|---|---|
| Qwen3-4B（baseline） | 任务 A | 任务 A | 任务 A |
| SearchSwarm-30B（baseline） | 任务 A | 任务 A | 任务 A |
| RoleMAS（我们的方法） | **任务 B** | **任务 B** | **任务 B** |

- **任务 A**：评测两个 baseline。2027-01-02 起已经安排在我们自己的机器上跑，**开始之前先问负责人还要不要跑**。要跑就照 [BASELINES.md](BASELINES.md) 做。
- **任务 B**：先训练我们的团队，训练完自动接着评测。训练不联网，要 6 张以上 80 GB 的卡，建议 16 张。评测要联网和 DeepSeek key。

两个任务互不依赖。下面只写任务 B。

**不要做别的**：不跑消融、不拆解对照、角色互换和其他种子，不跑单测。不要改代码、prompt、超参、题目、模型、搜索服务和判分模型。依赖、路径、下载和提交作业这类环境问题可以自己解决。

## 2. 先准备好

1. **结果目录**，下面叫 `RESULTS`。如果任务 A 的新结果已经在这台机器上，就用那个目录，三个团队的结果放在一起才能打出完整的主表；没有就新建一个空目录。不要用以前的结果目录，里面有旧结果时脚本会停下来。
2. **搜索缓存目录**，下面叫 `CACHE`。三个团队要共用同一份缓存，这样搜同一个问题看到的是同样的网页：请向负责人要任务 A 这次用的那一份。只训练、还不评测的话可以先不管。
3. **下载模型和数据的目录**，下面写成 `<数据目录>`，里面有 `models/` 和 `paths.sh`。以前下载过的接着用。
4. 评测时要一个有余额的 DeepSeek key。key 只放进环境变量，或者放进权限 600 的文件，不要写进代码、日志、命令行参数或提交里。

## 3. 更新代码，下载训练数据

```bash
cd caesar-mas-ca
git status --short            # 应当没有输出；有本地改动先告诉负责人，不要直接覆盖
git pull
pip install -r requirements.txt
grep -c "structured=True" rolemas/train.py   # 打印 1 才是训练也用新规程的代码
python scripts/download_assets.py --root <数据目录>
```

已经下载过的部分会跳过。第一次下载训练数据约 170 GB：训练题（很小）、训练时搜索用的 1488 万篇网页和它们的向量、读查询的模型 Qwen3-Embedding-8B。下载完会在本机建成 80 GB 的索引，然后自动删掉其中 152 GB 的原始文件，所以这一步要留出约 250 GB 空间。断了重跑同一条命令。访问不了 huggingface.co 时先 `export HF_ENDPOINT=https://hf-mirror.com`。

最后应当看到 `none of the 1266 questions of BrowseComp is trained on`，并且 `<数据目录>/openresearcher/index/index.json` 存在。

## 4. 训练，再评测

```bash
source <数据目录>/paths.sh                                    # 下载脚本更新过它，要重新读一次
export RESULTS=<结果目录> CACHE=<搜索缓存目录>                   # 放在 source 后面
export DEEPSEEK_KEY_FILE=<权限 600 的文件>
export RUNS=<放训练输出的目录>                                  # 要约 900 GB，不设就是仓库里的 runs/
SYSTEMS=ours nohup bash scripts/run_main.sh > main.log 2>&1 &
```

默认用这台机器的全部显卡，只用一部分就写 `run_main.sh 4,5,6,7,8,9,10,11`。它依次做三件事：在这些卡上启动离线搜索服务，训练 90 次更新，关掉搜索服务后用训练好的团队评测 GAIA 和 BrowseComp，最后打印主表。离线搜索不占单独的卡。

- **资源**：6 张以上 80 GB 的卡，建议 16 张；内存合计约 500 GB。少于 6 张时脚本会自动换成另一种训练方式，那样的结果不能用。
- **多台机器**：代码、数据目录和 `RUNS` 放在共享目录，每台机器同时运行同一条命令，前面加上 `NODES=2 NODE_RANK=0`（第二台写 1）和 `MASTER_ADDR=<第一台的主机名>`。
- **显卡机器不能联网，或者还没有 key**：前面加上 `TRAIN_ONLY=1`，只训练。训练完在能联网、也看得到 `RUNS` 的机器上再运行同一条命令，去掉 `TRAIN_ONLY=1`，它发现训练已经完成，就直接评测。
- **断了**：重新运行同一条命令。训练每 10 次更新存一次档，会从最近的存档接着跑，换卡数也可以；评测从最近做完的一批接着跑。

### 4.1 盯住开头

**训练代码还没有在 GPU 上用真正的权重跑过，只在 CPU 上用小模型验证过流程，所以开头请盯着。** 按顺序看三个地方：

1. `$RUNS/search_node0_gpu*.log`：出现 `ready after ... s, port 8765`，说明离线搜索服务起来了。
2. `$RUNS/rolemas_s1.out`：先出现 `[dev] u=0 accuracy_rule=...`，这是训练前在 64 道监控题上的成绩，要等这些题全部答完才会打印。
3. 同一个文件里出现 `[u0] S=... rounds=... total=...s`，后面跟着几行统计：平均几轮、没有新发现时问了几次要不要继续和其中几次选了 DONE、每个 Worker 几步、显存峰值、剩下的更新大约还要几小时。

**请把第一次更新后的这几行原样发给负责人，然后继续跑，不用等回复。** 只有下面两种情况先停下来问：预计剩余时间超过 5 天；大多数轨迹跑满 20 轮（统计里 `by the round limit` 后面的数占一半以上）。

16 张 A100 上估计要半天到 4 天，没有实测过，以脚本打印的为准。

### 4.2 评测

训练完会自动开始，先打印一行请求数和费用的估算，再依次出现 `gaia ours decompose`、`browsecomp ours decompose`、`browsecomp_rest ours decompose`。`RESULTS` 里有 SearchSwarm 那一组的新结果时按它的用量估算；没有时上限是已经用掉的次数加 100,000 次（约 75 美元），到了会自己停下。

## 5. 停下来了怎么办

先看日志结尾，处理完原因以后重新运行同一条命令。不要删除 `RESULTS`、`CACHE` 和 `RUNS`。

| 看到的信息 | 怎么办 |
|---|---|
| `... holds results of protocol ..., search ..., leak filter ...` | `RESULTS` 里有旧结果。换一个新目录，不要删旧的 |
| `the limit of ... web requests is reached` | 请求数到了脚本自己设的上限。把日志结尾发给负责人，确认预算后加上 `MAX_REQUESTS=<更大的数>` 再跑 |
| `the account has no balance left` | 请人给 DeepSeek 充值，然后重跑 |
| `it does not accept the key` / `wrong key` | 检查 key |
| `... requests in a row failed` / `did not answer`（评测时） | 网络问题，恢复后重跑 |
| `has only told us to wait for ... minutes`（判分时） | 判分一直被限流。过一会儿重跑同一条命令，已经判过的不会重新付费 |
| `the search engine did not start` 或 `the search engine at 127.0.0.1:... does not answer`（训练时） | 看 `$RUNS/search_*.log` 的结尾。端口被占就加 `SEARCH_PORT=8766`；显存不够多半是卡上有别的程序 |
| `out of memory, continuing with gen_tokens = ...` | 不用管，程序已经自己调小了 |
| 训练时 `CUDA out of memory` 退出 | 加上 `EXTRA="--set gen_tokens=120000 --set planner_gen_tokens=60000 --set train_tokens=8192"` 重跑。这三个数只影响显存和速度，不影响结果 |
| `... was begun with other settings ... (protocol) and cannot be continued` | `RUNS` 里有旧代码留下的 `rolemas_s1`，括号里是哪几项不一样。把它改名放到一边，再重跑 |
| `a reply of the Planner holds a token that its format excludes` | 代码有错。停下来，把 `rolemas_s1.out` 的最后 50 行发给负责人 |
| `$RUNS/rolemas_s1/stopped.json` 出现 | 连续三次更新数值异常。把这个文件和 `log.jsonl` 发给负责人 |
| `... holds batches that were made with other settings` | 代码或设置中途被改过，先弄清楚改了什么，不要直接删 |
| 其他报错 | 把对应日志的最后 50 行发给负责人，不要自己改算法绕过去 |

训练一开始就报错、需要反复试的时候，可以用 `bash scripts/smoke.sh`。它和正式训练走同样的路，只做两次很小的更新，全程离线。训练能正常开始就不用跑它。

## 6. 跑完交回什么

1. 最后的主表：`python scripts/collect_results.py $RESULTS`。表格下面应当只有一行 `Protocol v2, web search deepseek, leak filter dd1d6507: all`。三行的 `G-all` 和 `BC` 两列都不是 `--`，主表才算齐了。
2. 整个 `RESULTS` 目录：每次评测的 `result.json`、`per_question.json`、完整轨迹 `*_greedy.jsonl`，以及 `commit.txt`。
3. 训练目录 `$RUNS/rolemas_s1/` 里的 `config.json`、`log.jsonl`、`dev.jsonl`、`samples.jsonl`，还有 `$RUNS/rolemas_s1.out` 和 `$RUNS/search_*.log`。
4. 中途停过几次、什么原因、改过哪些参数。

训练好的权重 `$RUNS/rolemas_s1/final_model/`（约 70 GB）和 `CACHE` 留在服务器上，不要删，后面还要用。

BrowseComp 的题目和答案按官方要求不能以明文公开。`RESULTS` 里有解密后的内容，只能私下传，不要提交到 GitHub，也不要贴到公开的地方。
