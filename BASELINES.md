# 任务：跑主实验里的两个 baseline

这份文档写给负责跑实验的 agent，照着做就行，不需要了解别的背景。

> **2027-01-01 更正：先不要照这份文档跑。** 搜题目里的词会直接搜到别人公开的原题和答案，以前的评测都没有过滤。2026-12-31 跑的 966 题分数不能用，更早的 GAIA 127 题和 BrowseComp 300 题（v1、v2 都是）存疑、待查。过滤泄漏的代码在分支 `leak-filter` 上，要不要重跑、用哪套规程，等负责人定。重跑时用带过滤的代码，六次评测全部重新跑，结果放进新的目录。

## 1. 要跑什么

同一套多智能体流程，只换 Planner，在两个基准上各跑一遍。BrowseComp 的 1,266 题分成固定的 300 题和其余 966 题两次跑，所以一共六次评测：

| 结果目录 | 基准 | Planner | Worker |
|---|---|---|---|
| `gaia_qwen3_decompose` | GAIA，127 题 | Qwen3-4B-Instruct-2507 | Qwen3-4B-Instruct-2507 |
| `gaia_swarm_decompose` | GAIA，127 题 | SearchSwarm-30B-A3B | Qwen3-4B-Instruct-2507 |
| `browsecomp_qwen3_decompose` | BrowseComp，固定的 300 题 | Qwen3-4B-Instruct-2507 | Qwen3-4B-Instruct-2507 |
| `browsecomp_swarm_decompose` | BrowseComp，固定的 300 题 | SearchSwarm-30B-A3B | Qwen3-4B-Instruct-2507 |
| `browsecomp_rest_qwen3_decompose` | BrowseComp，其余 966 题 | Qwen3-4B-Instruct-2507 | Qwen3-4B-Instruct-2507 |
| `browsecomp_rest_swarm_decompose` | BrowseComp，其余 966 题 | SearchSwarm-30B-A3B | Qwen3-4B-Instruct-2507 |

**前四次已经跑完的话，只需要补后两次，但先看一眼那四次是怎么跑的。** 打开它们的 `result.json`：

- 没有 `"protocol"` 这一项：是用仓库代码跑的，但没有过滤泄漏，分数存疑，见开头的更正。补的时候 `$RESULTS` 和 `$CACHE` 用原来那两个目录，脚本看到已有的结果会自己跳过。
- 写着 `"protocol": "numbered-web-v2"`：2026-12-25 那一批就是这样。它用的是仓库以外改过的代码，搜索服务也不同，**不能**和仓库代码跑出来的 966 题合成一个数。先问负责人用哪一套，不要往那个目录里补。

2026-12-31 起，后两次已经在我们自己的机器上跑，开始之前先问负责人还要不要跑。

全部是推理：Worker 通过 DeepSeek 的搜索接口联网搜索，答案由 DeepSeek 判分。一个脚本依次跑完并打印结果表。

**只做这些评测。** 不要训练，不要跑单测、冒烟测试（`smoke.sh`）或 `run_main.sh`，也不要先拿几道题试跑。更早的说明里有 WideSeek-R1-4b 那一组，已经取消，不要跑。

**不要改动**代码、prompt、轮数、步数、题目和判分模型。这两组结果以后要和我们的方法放在同一张表里比，设置必须完全一样。

## 2. 开始之前需要人提供

- 能访问私有仓库 `yo666666yo/caesar-mas-ca` 的 GitHub 账号。
- 一台能联网的 Linux 机器，一张 80 GB 显存的 NVIDIA 显卡（SearchSwarm-30B-A3B 的权重就要 61 GB；有几张用几张，越多越快），约 80 GB 内存，约 90 GB 空闲磁盘，Python 3.10 或以上。
- 一个 DeepSeek key，账户里有余额，搜索和判分都用它。建议先充 100 美元，费用见第 4 节。
- 一个已经在 [GAIA 页面](https://huggingface.co/datasets/gaia-benchmark/GAIA)上同意条款的 Hugging Face 账号。没有的话，第 2 步下载时加 `--gaia-source modelscope`。

缺哪一样就先向人要，不要用别的模型、搜索服务或数据代替。key 只放进环境变量，或者放进权限 600 的文件，不要写进代码、日志、命令行参数或提交里。

## 3. 步骤

**第 1 步：代码和环境**

```bash
git clone https://github.com/yo666666yo/caesar-mas-ca.git && cd caesar-mas-ca
pip install -r requirements.txt
```

已经有这个仓库的话先 `git pull`。跑到一半也可以 pull，之后重跑同一条命令会接着跑。

**第 2 步：下载模型和题目**（约 70 GB，断了重跑同一条命令，已经下载过的会跳过）

```bash
huggingface-cli login
python scripts/download_assets.py --root /data/rolemas --only base swarm gaia browsecomp
```

`/data/rolemas` 可以换成任何目录。访问不了 huggingface.co 时先 `export HF_ENDPOINT=https://hf-mirror.com`。

**第 3 步：设好路径和 key**

```bash
source /data/rolemas/paths.sh
export DEEPSEEK_API_KEY=...        # 或者 export DEEPSEEK_KEY_FILE=<权限 600 的文件>
```

**第 4 步：开跑**

```bash
nohup bash scripts/run_baselines.sh > baselines.log 2>&1 &
```

- 默认用这台机器上的全部显卡：题目分给多个程序同时做，Qwen3-4B 组每张卡一个，SearchSwarm 组每两张卡一个。只用一部分就写编号，例如 `run_baselines.sh 0,1,2,3`。
- 已经做完的评测会跳过，搜过的结果在 `$CACHE` 里，不会重复收费。
- 只有一张卡时，SearchSwarm 只在写计划时搬上显卡，Worker 干活时它待在内存里，这是正常的。显存不够时程序会自己调小批量再继续，不影响结果。

## 4. 跑的时候看什么

`baselines.log` 里是正在跑第几个评测，每个评测的详细输出在 `results/<结果目录>.<程序号>.out`（只有一个程序时是 `results/<结果目录>.out`）。每做完一批（多个程序时一批 8 题，否则 64 题）打印一行，题数只算这个程序自己做的：

```text
[eval] 64 / 127 questions done | 2026-12-22 03:10:00 | this batch: 6.2 rounds and 41 tool calls per question, 2380 new web requests, 95 min
```

（上面的数字只是示意。）耗时和请求数事先没有实测过，看到第一行以后可以按题数估算总量。

**费用。** 搜索按成功的次数收费，每千次 0.75 美元（[官网价目表](https://api-docs.deepseek.com/quick_start/pricing)，2026-12-21）；网页正文随搜索结果一起返回，打开网页一般不再收费。每题最多 20 轮、每轮 4 个 Worker、每个 Worker 19 次搜索或打开网页，也就是最多 1,520 次请求，实际多少取决于模型几轮停下。判分另外估计要几美元（实测每次约 400 个输入 token、400 个输出 token）。搜索和判分在 2026-12-21 用真的 key 试过，都正常。

**脚本有一个请求总数的上限，到了就自己停下**，免得账单失控。固定的 300 题已经跑完时，它按这 300 题的用量估算其余 966 题还要多少次请求、多少钱，打印在 `baselines.log` 开头，上限是已经用掉的次数加上估算的 1.5 倍。从零开始跑时没有用量可以参考，上限是 100,000 次（约 75 美元）。停下以后，把 `baselines.log` 的结尾和已经打印的 `[eval]` 行发给负责人，确认预算后用更大的上限接着跑，例如 `MAX_REQUESTS=300000 bash scripts/run_baselines.sh`（数的是 `$CACHE` 里的总数，包括以前的）；`MAX_REQUESTS=0` 表示不设上限。

## 5. 停下来了怎么办

先看 `baselines.log` 的结尾。处理完原因以后，**重新运行第 4 步的同一条命令**：跑完的评测会跳过，没跑完的从最近做完的一批（64 题）接着跑，搜过的网页都有缓存，不会重复收费。不要删除 `results/` 和 `$CACHE`。

| 看到的信息 | 怎么办 |
|---|---|
| `the limit of ... web requests is reached` | 见上面的「费用」 |
| `deepseek: the account has no balance left` 或 `the judge ... no balance left` | 请人给 DeepSeek 充值，然后重跑 |
| `deepseek: it does not accept the key` 或 `the judge ... wrong key` | 检查第 3 步的 key |
| `... searches in a row found nothing at all` | 搜索接口可能改了格式，把 `.out` 的最后 50 行发给负责人 |
| `... requests in a row failed` / `did not answer` | 网络问题，恢复后重跑 |
| `has only told us to wait for ... minutes`（判分时） | 判分一直被限流。过一会儿重跑同一条命令，已经判过的不会重新付费 |
| `out of memory, continuing with gen_tokens = ...` | 不用管，程序已经自己调小了 |
| `... holds batches that were made with other settings` | 说明代码或设置中途被改过，先弄清楚改了什么，不要直接删 |
| 其他报错 | 把 `results/<结果目录>.out` 的最后 50 行发给负责人，不要自己改代码绕过去 |

## 6. 跑完交回什么

`baselines.log` 最后一行是 `ALL SIX EVALUATIONS ARE FINISHED` 才算跑完。请交回：

1. `baselines.log` 里最后一张结果表（`RoleMAS` 那一行是空的，正常）。
2. 整个 `results/` 目录（不含模型权重）：每次评测的 `result.json`、`per_question.json`、完整轨迹 `*_greedy.jsonl`，以及 `commit.txt`（跑的是哪一版代码）。
3. 中途出过的问题：停过几次、什么原因、有没有改过 `MAX_REQUESTS` 或 `gen_tokens`。

请同时保留 `$CACHE` 目录。以后评测我们的方法时要用同一份网页缓存，这样三组搜同一个问题看到的是同样的网页。

BrowseComp 的题目和答案按官方要求不能以明文公开。`results/` 里有解密后的内容，只能私下传，不要提交到 GitHub，也不要贴到公开的地方。
