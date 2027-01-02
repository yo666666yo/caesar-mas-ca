# RoleMAS：多智能体系统的角色解耦 credit assignment（主实验代码）

团队是 Planner → 并行 Worker → Aggregator，一轮接一轮地工作，最多 20 轮：每一轮 Planner 派出最多 4 个 Worker，Aggregator 根据到目前为止的全部报告作答，Planner 看到每份报告的结论和这个答案后再派下一轮，或者回复 DONE 结束。每个 Worker 最多 20 步（19 次搜索或打开网页，再交报告）。

- **Planner** 从 SearchSwarm-30B-A3B 出发，用我们的 Planner credit 继续训练（全部参数）。
- **Worker** 从 Qwen3-4B-Instruct-2507 出发，用我们的 Worker credit 训练（全部参数）。
- **Aggregator** 是一份冻结的 Qwen3-4B-Instruct-2507，不训练。所有对比的团队都用同一份，团队成绩也由它算。

这个仓库只放主实验：两种 credit 的训练，以及 GAIA / BrowseComp 上三组团队的对比评测。**交给别的 agent 跑剩下的主实验，直接发 [HANDOFF.md](HANDOFF.md)**：它写了 2027-01-02 时还剩什么、怎么跑、出错怎么办。自己跑实验看第一节；只跑两个 baseline 看 [BASELINES.md](BASELINES.md)。

**现状**

- 我们的方法还没有训练过。仓库里没有结果数字。
- **训练和评测用同一套规程（v2）**，2027-01-02 定的：Planner 只能写出编号行或 DONE，没有进展时另开一段对话问它要不要继续，Worker 按编号打开搜索结果。见第二节的第 1、10、11 条和第三节的「v2 规程」。之前用 v1 格式开始的训练不能续跑，脚本会拒绝。
- **2027-01-02 以前跑出来的评测分数都不能用**，三个团队的 GAIA 和 BrowseComp 全部要用现在的代码重跑，结果放进新的目录。搜题目里的词会直接搜到别人公开的原题和答案，以前的评测都没有过滤：2026-12-31 跑的 966 题里，两组各有九成上下的题搜到了原题。现在的代码有过滤，见第三节的「泄题过滤」。
- 单测共 180 个，含依赖 torch 的 38 个，全部通过。其中 2 个用多个进程模拟多张卡：3 个进程一起算出的更新、分数和读数与单进程一致，断点续跑和换进程数续跑也一致。
- 完整流程（训练、断点续跑、评测、冒烟脚本、离线检索服务）只在 CPU 上用随机初始化的小模型跑通过（Planner 用的是同样结构的 MoE 小模型，也用真正的 Qwen 分词器试过）。**没有在 GPU 上、也没有用真正的权重跑过**，显存和耗时都没有实测。DeepSeek 的搜索、打开网页和判分已经用真的 key 单独试过，都正常。离线检索的真实数据只核对过格式：1488 万个向量的顺序逐条对过，语料抽看了三个文件，整个索引没有真的建过。出错请把报错发回来，不要自己改代码绕过去。
- **2026-12-27 以前拉过代码的请先 `git pull`，再用原来的目录重跑一遍第 2 步的下载命令**（会多下约 170 GB，并更新 `paths.sh`）：那天训练数据从 BrowseComp-Plus 换成了 OpenResearcher，训练时搜的语料也换成它自带的 1488 万篇网页，检索从 BM25 换成向量检索。以前下载的 BrowseComp-Plus 和 BM25 索引用不到了，可以删。

## 一、跑主实验

需要 6 张以上 80 GB 的卡（例如 A100 80 GB），有几张就用几张，建议 16 张；内存合计约 500 GB（多台机器时分摊），共享磁盘约 1.1 TB（模型 84 GB，离线检索的索引 80 GB，续跑用的存档约 420 GB，写新存档时新旧并存），Python 3.10 或以上。这些是按参数量估算的，没有实测。磁盘不够就加 `EXTRA="--set save_every=0"`，不存档，但断了只能从头跑。

**1. 装环境**

```bash
git clone https://github.com/yo666666yo/caesar-mas-ca.git && cd caesar-mas-ca
pip install -r requirements.txt
```

**2. 下载模型和数据**（共约 236 GB，最大的是语料的向量 122 GB 和 SearchSwarm-30B-A3B 61 GB；断了重跑同一条命令，已完成的会跳过）

```bash
huggingface-cli login                              # 只有 GAIA 需要，先在它的页面上同意条款
python scripts/download_assets.py --root /data/rolemas
```

语料和向量下载完会在本机建成 80 GB 的索引，然后自动删掉下载的 152 GB，这期间最多占约 320 GB 磁盘。以前下载过模型的，用原来的目录再跑一遍同一条命令，只补缺的部分，并更新 `paths.sh`。

**3. 填 key**：评测只要一个 DeepSeek key，联网搜索和判分都用它，训练不需要。可以直接 `export DEEPSEEK_API_KEY`，也可以把 key 放进权限 600 的文件，像下面这样只给路径。

**4. 一条命令跑完**

```bash
source /data/rolemas/paths.sh
export DEEPSEEK_KEY_FILE=...
nohup bash scripts/run_main.sh > main.log 2>&1 &           # 默认用这台机器上的全部显卡；只用一部分就写 0,1,2,3,4,5,6,7
```

它先训练我们的团队，再在 GAIA 和 BrowseComp 上评测三个团队并打印主表，除此之外不跑任何别的东西。已经有结果的评测会跳过；baseline 正在别处同时跑的话，前面加上 `SYSTEMS=ours`，只评测我们的团队。中途断了就再跑同一条命令，做完的部分会跳过，训练从最近的存档接着跑。

- **只有训练机没有网**：先 `TRAIN_ONLY=1 bash scripts/run_main.sh`，再到能联网的机器上跑评测（第三节）。
- **多卡怎么用**：每张卡一个进程，约八分之一的卡放 Planner，其余的放 Worker 和 Aggregator，生成和算 credit 时分头做；更新时所有卡一起训练，权重和优化器状态切开放。评测时题目分给所有卡，30B 的团队每两张卡一个程序。
- **离线检索不用另外起**：训练脚本会先在同样的卡上启动检索服务（每台机器一个），等它就绪再开训，训练完自动关掉。索引和读查询的模型平均分在放 Worker 的卡上，16 张卡时每张约 3 GB，8 张卡时约 7 GB。日志在 `runs/search_*.log`。
- **多台机器**：代码、模型、数据和 `RUNS` 放在共享目录，在每台机器上同时运行同一条命令，前面加上 `NODES=2 NODE_RANK=0`（第二台写 1）和 `MASTER_ADDR=<第一台的主机名>`。每台机器各起一个检索服务，都读共享目录里的索引。训练完只有第一台接着做评测。
- **不到 6 张卡**：30B 放不下全参数训练，脚本会自动改用 LoRA 训练 Planner，最多用两张卡。这和论文的设置不同，不要用来出主表。
- **换种子**：`SEED=2 bash scripts/run_main.sh`。
- **先跑两个 baseline**：它们不用训练，可以现在就跑，`bash scripts/run_baselines.sh`，说明见 [BASELINES.md](BASELINES.md)。结果放在同一个目录，主脚本会跳过它们。

**5. 请先看训练的第一步**。`runs/rolemas_s1.out` 在第一次更新后会打印类似下面的几行，请发回来：

```text
  平均几轮（90% 在几轮以内，最长几轮）；分别有多少条轨迹因为 DONE、轮数用完、Planner 的对话太长而结束
  asked ... times whether to go on: 没有新发现时问了几次要不要继续，其中几次它回答 DONE
  Workers: 一共执行了多少个，平均几步（90% 在几步以内，最长几步）；对话平均多少 token；其中多少个用来训练
  told to hand in: 因为次数用完、因为快到长度上限而被要求交报告的比例；被截断的回复数
  generation / credit / update 各用多少秒，显存峰值，剩下的更新大约还要几小时
```

如果大多数轨迹都跑满 20 轮，或者预计时间太长，先停下来告诉我们。开销大致和平均轮数成正比，最直接的调法是 `EXTRA="--set rounds=8"`。

**评测的搜索费用**：每题最多 20 轮 × 4 个 Worker × 19 次 = 1,520 次请求，实际次数取决于 Planner 几轮停、Worker 搜几次，见每次评测 `result.json` 里的 `tool_calls_per_question`。DeepSeek 搜索每千次 0.75 美元，网页正文随结果返回，打开网页一般不再收费。评测每做完一批题会打印一次实际请求数，可以据此估算总费用。搜索结果按请求缓存在 `$CACHE`，三个团队共用，重跑不会再发请求。想换成 Tavily 就设 `SEARCH=tavily` 和 `TAVILY_API_KEY`，但要比较的团队必须都用同一家。

### 下载的内容

`download_assets.py` 下载全部模型和数据，按固定的题号取出训练题，并在本地建好离线检索的索引。只训练的话用 `--only base swarm questions embedder index`，只跑 baseline 用 `--only base swarm gaia browsecomp`。

| 内容 | 下载地址 | 大小 | 环境变量 |
|---|---|---|---|
| Worker 的初始权重，也是冻结的 Aggregator：Qwen3-4B-Instruct-2507 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 （[ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3-4B-Instruct-2507)） | 8.1 GB | `MODEL` |
| Planner 的初始权重 SearchSwarm-30B-A3B | https://huggingface.co/SearchSwarm/SearchSwarm-30B-A3B | 61 GB | `SWARM` |
| 训练题 OpenResearcher-Dataset（6,102 题，用其中 2,937 题） | https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Dataset | 只取题目和答案，很小 | `TRAIN` |
| 离线语料 OpenResearcher-Corpus（14,878,084 篇网页） | https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Corpus | 30 GB | 建进 `INDEX` |
| 语料的向量 OpenResearcher-Indexes | https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Indexes | 122 GB | 建进 `INDEX` |
| 读查询的模型 Qwen3-Embedding-8B | https://huggingface.co/Qwen/Qwen3-Embedding-8B （[ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3-Embedding-8B)） | 15 GB | `EMBEDDER` |
| GAIA validation | https://huggingface.co/datasets/gaia-benchmark/GAIA （需同意条款；或加 `--gaia-source modelscope`） | 0.1 MB | `GAIA` |
| BrowseComp 原版（加密 CSV） | https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv | 1.2 MB | `BC_CSV` |
| **Ours 的权重** | **还没有**，要先训练，产物在 `runs/rolemas_s1/final_model/planner` 和 `.../worker` | | `OURS` |

- **训练题**：OpenResearcher 的题目整理自 MiroVerse，16 个子集是同样的 6,102 道题配不同的轨迹，我们只用题目和答案，不用轨迹。`answer` 是标准答案，不是模型的输出：同一道题在 16 个子集里答案都相同，论文也写明生成轨迹的模型看不到它。**6,102 题里只有 2,937 题能用**，因为团队成绩是 Aggregator 给出标准答案原文的概率，答案太长就学不到东西。去掉的是：答案超过 5 个词的 2,613 题，不是英文的 344 题，数学公式 163 题，要读附件的 30 题，是非题 12 题，重复的 3 题。规则在 `rolemas/data.py: why_not`。用种子 2027 留出 64 题只做监控，其余 2,873 题训练，题号在 `data/openresearcher_split_seed2027.json`。它们和 BrowseComp 的 1,266 题、GAIA validation 的 165 题没有重复，下载脚本会再查一遍。
- **离线检索**：语料的作者已经用 Qwen3-Embedding-8B 给每篇网页算好向量。我们取每个向量的前 1,024 维（原来 4,096 维，这个模型支持这样截短），和全部 1488 万篇逐一比较，不做近似。在 12,000 个公开向量上试过，完整向量下最近的那一篇，99.5% 仍在截短后的前 10 名里。返回给 Worker 的格式和联网搜索一样：编号、标题、和查询最相关的 120 个词。索引建好以后可以单独试：`python -m rolemas.corpus serve --index $INDEX --encoder $EMBEDDER`，另开一个窗口 `python -m rolemas.corpus query "director of inception"`。
- **访问不了 huggingface.co** 时，先 `export HF_ENDPOINT=https://hf-mirror.com`（这条没有实测）。

**key 只从环境变量读**，不出现在命令行参数、日志或仓库里；`.env` 已经在 `.gitignore` 里，`.env.example` 只有变量名。

## 二、方法和代码的对应

一道题有 G = 4 条根轨迹，每条从头跑到 Planner 写 DONE 或第 20 轮结束。从第 2 轮起，Planner 每次下笔之前先抛一次硬币：还没分叉过的轨迹有一半的机会在这里分成两条，同一个局面写两次计划，然后各自跑到底。分叉前的轮次两条共用，不会重跑。

| 方法 | 在哪里 |
|---|---|
| 多轮流程、途中分叉、DONE、`(uses report r.k)` 标记 | `team.py: run_team, plan, report_results` |
| 计划的格式：生成时逐 token 限制，采样和更新用同一个受限的分布 | `plan_format.py: PlanFormat`，`policy.py: draw, _support` |
| 没有新发现时另开一段对话，让 Planner 选 DONE 或 MORE；这次回复就是这一轮的决定，照常算 Planner credit，在写下它的那段对话里训练 | `team.py: stalled, report_results`，`Rollout.decided`，`credit.py` 第 5 步 |
| 团队成绩 = 冻结的 Aggregator 给参考答案的概率，只做前向 | `credit.py: Scorer` |
| 回报 = 0.97^(轮数 − 1) × 最终成绩，多跑一轮打一次折 | `planner_ca.py: Path.discounted` |
| Planner 每次下笔都和同一个局面下的别的选择比：第 1 轮和同题其他根轨迹比；分叉的那一轮和另一条分支比；其他各轮和「在这一轮之前停下」比，所以写 DONE 是 0 分 | `planner_ca.py: plan_credits` |
| 扣掉 Worker 的运气：每一轮减去 β·0.97^(这一轮的序号 − 1)·Σ(单读分 − 预期单读分)。单读分（论文的 S_k）= Aggregator 只读这一份报告时给参考答案的概率，直接算；预期单读分（Ŝ_k）= Worker 模型在动手前的读数，要学 | `credit.py: alone_key` 和第 4 步，`team.py: alone_read`，`planner_ca.py: Path.values` |
| β 用历史批次回归估计，各轮共用一个 | `planner_ca.py: BetaEstimator`（题内居中后的最小二乘，只用过去的批） |
| 按子任务类型检查「单读分 − 预期」的均值，偏了就重新校准预期并调小 β | `planner_ca.py: BucketCalibrator`（类型 = 第 1 轮或之后各轮 × 预期单读分的分位数桶） |
| 一份报告的贡献 = 这条轨迹的回报 − 「没有这份报告、这一轮结束就停」的成绩 − 后面各轮 Worker 的运气。换个说法：它在自己那一轮结束时的留一贡献，加上后面几轮又多拿的分 | `worker_ca.py: report_contribution`，`credit.py` 第 1、3 步 |
| 读数 = 两个保留 token 的 logit 之差，和 Worker 共用参数，不设 critic。Worker 的逐步 credit 用每步之前和交卷后的读数，它们预测的是上面的贡献 | `policy.py: read, _readout` |
| 读数看得到计划；Worker 行动只看原题和自己的子任务 | `prompts.py: read_message`，`team.py: step_reads` |
| 一个 Worker 的整条轨迹只前向一次：所有步的训练和所有读数都在这一次里 | `sequences.py: Sample`，`policy.py: _pack, read, update` |
| 生成时保留 KV cache，每一步只读新内容 | `decoding.py` |
| 必须附原文，编造原文记最低分 | `evidence.py`，`worker_ca.py: worker_credit` |
| 每步 credit 用 GAE，裁剪目标，一步内 token 共用 credit；「实际贡献 − 交卷后读数」按小权重计入 | `worker_ca.py: step_advantages`，`policy.py: update` |
| 预期单读分低的子任务在推理时剪掉 | `evaluate.py: prune`，`--prune-threshold` |

实现细节：

1. **Planner 的 20 轮是一段对话。** 每一轮之后告诉它：每一行的子任务和状态，通过核查的报告给 `Finding` 和 `Candidate answer` 两项（不给引文），再加 Aggregator 当前的答案；看不到 Worker 的搜索过程。对话按 token 保存，训练时一段对话只前向一次。对话快到 24,576 token 时工作就此结束。
   - **没有新发现时**：一轮下来没有新的、通过核查的发现，就在给 Planner 的话后面加一句提醒。连续两轮没有，或者这一轮派的全是做过的任务，下一次决定就放进另一段对话：把题目、派过的任务、已有的发现和当前答案各列一遍，不给它看自己以前的计划，让它回复 `DONE`，或者 `MORE` 加新的计划。选 `MORE` 的计划执行完以后，再把平常那段对话重新打开，里面有全部经过，只是没有 `MORE` 这个词。
   - **这次决定的 credit**：另开的对话只是换一种方式把同一个局面给 Planner 看，开不开也只取决于局面，所以它的回复就是这一轮的决定，算法不用改。`DONE` 和「现在就停」一样，是 0 分；`MORE` 连同后面的计划，按比停下多拿了多少记分；正好在这一轮分叉时，两条各问一次，互相比。轨迹记住每次决定写在哪段对话的哪个位置（`Rollout.decided`），训练时每段对话是一条序列，只训练当时在里面写下的回复。重新打开的对话开头有以前的计划，那是提示词，不在那里训练。
2. **后面各轮的 Worker 也只看原题和自己那一行**，需要的已知事实由 Planner 写进子任务。接着第 r 轮第 k 行的报告做的行，行末写 `(uses report r.k)`。这个标记在发给 Worker、Aggregator 和读数之前都会去掉，只记日志，不影响任何 credit。标记指向没给 Planner 看过的报告时忽略，并记在 `invalid_uses`。
3. **DONE 是一份普通的计划。** 除了分叉的那一轮，它的 credit 恰好是 0；继续派的那一轮按「比停下多拿了多少」记分。打折按比例，成绩再低也不会因此不派：成绩 0.40 时下一轮要涨到 0.413 以上才值得，0.02 时涨到 0.021 就值得。
4. **硬币在下笔之前抛，运气按它自己那一轮打折。** 这两点保证 credit 是期望回报的无偏梯度，`tests/test_planner_ca.py` 在一个最多三轮的小问题上穷举所有结果核对过。跑完以后再从走过的轮次里抽一个来分叉，或者把所有运气都按最后一轮打折，都会带来偏差。分叉后的两条各算一半权重，共用的部分只算一次。
5. **credit 只用整批的一个标准差缩放**，不按题、不按轮、不按组除。
6. **读数的问话不进入 Worker 的上下文。** 每一步之前，在 Worker 当前的对话后面接一段「计划 + 你在第 k 行」，读完就丢，动作仍然从不带这段话的上下文生成。实现上，这些问话都接在整条对话的后面，用注意力掩码让每一段只看得到它该看的那部分对话，互相看不到，位置编号也从分叉处接着数，所以结果和一段一段单独算完全一样（`tests/test_policy_torch.py` 逐个核对过读数和梯度），但 20 步只要一次前向。交卷后的读数用另一段短对话：题目、子任务、交上来的报告，不带搜索历史。
7. **扣运气的那一项和 Worker 的读数是两套。** 单读分由冻结的 Aggregator 直接算：只给它这一份报告，不写是第几轮的，算它给参考答案的概率；被丢弃的报告取没有任何报告时的成绩，不是 0。预期单读分是 Worker 模型动手前另读的一次（`prompts.py: READ_ALONE`），只看原题和子任务，回归目标就是单读分；不能拿逐步 credit 的起点读数代替，那个预测的是报告的贡献，后面几轮多拿的分也在里面。**`subtract_luck` 是手动开关**：`false` 时 β = 0，运气留在 Planner 和 Worker 两边的 credit 里，两个分照样算、照样记，读数也照样训练，之后随时可以打开。要不要开，先看日志里的 `expected_vs_alone`（预期和实际单读分的相关）和 `calibration`：β 是拿单读分回归出来的，预期学得不好时 β 不会自己变小，这时 Planner 派得好的一部分功劳会被当成运气扣掉。
8. **证据核查三种结果。** 报告里 `Evidence: "..."` 的引文都能在这个 Worker 看到过的检索结果里逐字找到，才交给 Aggregator 和 Planner。有引文对不上（编造）：报告丢弃，这个 Worker 的 credit 按贡献 −1、权重 1 计算。没有任何引文：报告丢弃。被丢弃的报告不给 Aggregator 看，但 Planner 知道这条路没走通，会换一条再派，所以它的贡献照样按上面的公式算，不是 0；交卷后的读数也会被告知报告被丢弃了。这样，如实写 nothing found 的 Worker 能拿到后面补救回来的分，猜一个答案让 Planner 提前停下的拿不到。读数的回归目标始终是实际贡献，所以 −1 的罚分不会进入读数，也不会进入 Planner 的校正成绩。
9. **Aggregator 总是 greedy**，训练时也是，不给成绩带来额外的随机性。它的权重不更新，也不存进 `final_model`。
10. **采样和更新用同一个分布、同一串 token**：去掉两个保留 token，除以温度，Planner 再去掉格式不允许的 token，最后在剩下的里面做 top-k 截断（`policy.py: _sampling_logits, draw, _support`）。对话从头到尾按 token 保存，模型写的是什么、看到的是什么，训练时就是什么，不会解码后重新编码；只有模型真的采样到结束符时才训练它，到长度上限被截断的回复不补。第二步优化沿用采样时的候选集合。
11. **Planner 受限的分布怎么算**（`plan_format.py`）。写到第 i 个 token 时，`P(z) = exp(f_z / T) / Σ exp(f_z' / T)`，只在候选集合 A_i 里求和，集合外的概率是 0；f 是 logit，T 是温度。A_i 分三步得到，顺序不能换：先去掉两个读数用的保留 token，再去掉格式在这个位置不允许的 token，最后留下 logit 最大的 20 个。
    - **格式允许什么**：第 1 轮必须从 `1` 开始；之后各轮可以是 `1` 或 `DONE`；被问要不要继续时是 `DONE` 或 `MORE`，`MORE` 后面换行再从 `1` 开始。编号后面是 `.`，每行正文以字母或数字开头，至少 3 个 token，之后可以换行或结束。新的一行只能是下一个编号，写满 4 行或者剩下不到 10 个 token 时只能结束。同一行里不重复 5 个 token 的短语。特殊 token、尖括号、制表符不能出现。
    - **更新时怎么对上**：允许什么只取决于这次回复已经写下的 token 和它的种类（`Form`：是不是第 1 轮、最多几行、最多几个 token、是不是另开的那段对话），和模型参数无关，所以更新时用同一段代码就能找回同样的集合，算出的正是当时抽样的概率。回复里如果有格式不允许的 token，说明代码有错，会直接报错，不会悄悄跳过。
    - **只剩一个候选时**，比如第一行的 `1` 和 `.`，概率是 1，没有梯度。
    - 评测时不抽样，取同一个分布里概率最大的 token，所以训练和评测的格式完全一样。
12. **前 8 次更新是热身**：β = 0；Worker 的 λ 和 w 从 1 线性降到设定值（读数还没训练时用 C − V[t]，对任意读数都无偏）。
13. **所有 Planner 都不开思考**，直接写计划，三组的写法和 token 上限一致。
14. **Worker 太多时只训练一部分。** 轮数一多，一次更新可能执行上千个 Worker。Planner 的 credit 用到全部，Worker 自己最多随机抽 512 个来算 credit 和训练（`train_workers`），开销有上限，方向不变。
15. **步数和长度的上限。** 每个 Worker 最多 19 次工具调用，用完后要求它交报告。对话快到 16,384 token 时也会提前要求交报告，所以每条对话都能完整地拿来训练，不会被跳过。每次工具返回最多显示 800 token（英文网页一般到不了，防的是没有空格的长文本）。
16. **没有换报告。** 后面各轮的计划依赖前面的报告，兄弟计划之间换不了；第一轮单独换，离线验证也没过门槛。

## 三、分步运行

`run_main.sh` 做的事都可以单独跑。先 `source /data/rolemas/paths.sh`。

### 单测和冒烟测试（可选，主实验不需要）

```bash
python -m unittest discover -s tests -t .          # 180 个单测，约一分钟，不下载东西
bash scripts/smoke.sh                              # 全部显卡，和正式训练走同样的路；也可以写 0,1,2,3,4,5,6,7
```

`smoke.sh` 全程离线、不需要 key，预计一小时以内：启动离线检索，做 2 次更新（每次 2 题 × 2 条根轨迹，最多 4 轮，中间存一次状态），然后在 4 道监控题上各做一次按计划执行、不拆解对照和按预期单读分剪枝的评测。最后打印 `smoke test passed`。

### 训练

```bash
bash scripts/run_train.sh all "1 2 3" &        # 全部显卡，种子 1、2、3 依次跑；也可以写 0,1,2,3,4,5,6,7
```

等价的两条命令（16 张卡，第一条打印 `ready` 以后再运行第二条）：

```bash
python -m rolemas.corpus serve --index $INDEX --encoder $EMBEDDER &
torchrun --standalone --nproc_per_node 16 -m rolemas.train --planner-model $SWARM --worker-model $MODEL --out runs/rolemas_s1 --seed 1 \
    --train-data $TRAIN/train.jsonl --dev-data $TRAIN/monitor.jsonl --index 127.0.0.1:8765 --offload
```

Aggregator 默认用 `--worker-model` 那份权重另外加载一份，要换就加 `--aggregator-model`。

- 默认每条曲线 90 次更新，每次 8 题，每题 4 条根轨迹，每条最多分叉一次、最多 20 轮。也就是一次训练用到 2,873 题里随机的 720 题。
- **Planner 和 Worker 都训练全部参数**，lr 1e-6。fp32 主权重和 AdamW 状态按层切开，每个进程保管一份，放在内存里；更新时一层一层地拼到显卡上算。
- **存档**可以换卡数续跑，例如 16 张卡存的档用 8 张卡接着跑。
- **按参数量估算的资源（没有实测）**：显存，放 Planner 的卡 61 GB 权重加约 10 GB 的 KV cache，放 Worker 的卡 16 GB 权重加最多约 30 GB 的 KV cache，再加离线检索的一份（索引 30 GB 和 16 GB 的模型，除以这些卡的张数）；更新 Planner 时每张卡约 180 GB 除以卡数，再加 16 GB 和约 20 GB 的激活。内存，两个模型的主权重和优化器合计约 420 GB；语料的正文留在磁盘上，用到哪篇读哪篇。
- 断了重跑同一条命令：每 10 次更新存一次完整状态（两个模型、优化器、β 的历史、分桶校准），从存档续跑；训练题、配置、规程或算法和存档时不一样就拒绝续跑，并说出是哪几项。某个模型出现非有限的损失或梯度时只跳过它这一次更新；连续三次更新都有这种情况就停止并写 `stopped.json`。
- 64 道监控题每 30 次更新用规则判分看一次（`dev.jsonl`），只是监控，不用来挑 checkpoint。
- 消融：`NAME=two_rounds EXTRA="--config configs/ablations/two_rounds.json" bash scripts/run_train.sh all "1 2 3"`，配置见第五节。

每条曲线的输出在 `runs/<name>_s<seed>/`：`config.json`、`log.jsonl`（每次更新的最终成绩和第一轮成绩、轮数和结束原因、没有新发现时问了几次要不要继续和其中几次选 DONE、β、分桶校准、报告的核查结果、写 nothing found 的报告占多少、候选答案写错的占多少、写错之后 Planner 马上停下的占多少、读数和实际贡献的相关、预期和实际单读分的相关、Worker 的步数和对话长度、token 和耗时）、`dev.jsonl`、`samples.jsonl`（每 5 次更新存一条根轨迹，分叉过的存两条，含 Planner 的每次回复、哪几次是被问要不要继续时写的，以及 Worker 每一步的读数和 credit）、`final_model/planner` 和 `final_model/worker`（两个完整模型，约 61 GB 和 8 GB；不到 6 张卡时 Planner 只存 LoRA 的小矩阵，约 0.5 GB，用的时候配上原版 SearchSwarm）。

### 评测（主实验三组）

三个系统用同样的流程（最多 20 轮，Planner 自己写 DONE）、同样的 prompt 和上限、同一个冻结的 Aggregator（`$MODEL`）：

| 系统 | Planner | Worker |
|---|---|---|
| `qwen3` | 基座 Qwen3-4B（`$MODEL`） | 基座 Qwen3-4B（`$MODEL`） |
| `swarm` | SearchSwarm-30B-A3B（`$SWARM`） | 基座 Qwen3-4B（`$MODEL`） |
| `ours` | SearchSwarm-30B-A3B 经我们的 Planner credit 训练后（`$OURS/planner`） | Qwen3-4B 经我们的 Worker credit 训练后（`$OURS/worker`） |

`ours` 就是 `swarm` 这一组再经过我们的训练，所以这两行的差别来自训练；训练里 credit 规则本身的作用，要看用同样初始模型、同样数据的消融（第五节的 `shared_reward`）。

要分清两种角色各贡献多少，再跑 `SYSTEMS="ours_planner ours_worker" bash scripts/run_eval.sh 0`，对应论文的角色互换表：`ours_planner` 是训练后的 Planner 配基座 Worker，`ours_worker` 是原版 SearchSwarm Planner 配训练后的 Worker。

```bash
source /data/rolemas/paths.sh
export OURS=$PWD/runs/rolemas_s1/final_model
export DEEPSEEK_KEY_FILE=...                            # 或者直接 export DEEPSEEK_API_KEY

bash scripts/run_eval.sh          # 全部显卡；3 个系统，GAIA 和 BrowseComp，按计划执行和不拆解对照，最后打印主表
```

单条命令的写法见 `python -m rolemas.evaluate -h`。几点说明：

- **多轮带来多少**：如果强制在第 1、2、4、8 轮停下，团队当时的答案也会判分（`greedy_accuracy_after_round`），`greedy_rounds` 里有平均轮数、结束原因，以及从第 1 轮到最后由错改对、由对改错的题数。`collect_results.py` 会打印每个系统的这条曲线。
- **GAIA**：validation 里没有附件的 127 题（Level 1/2/3 为 42/66/19），联网搜索，分 Level 报告。主指标是 DeepSeek 判分，同时保留 GAIA 官方的 quasi-exact match（`greedy_accuracy_rule`）。
- **BrowseComp**：主表用原版全部 1,266 题，分两次评测：`browsecomp` 是固定的 300 题，`browsecomp_rest` 是其余 966 题，`collect_results.py` 合成一个数（`BC` 一列；只有 300 题时这一列空着，看 `BC-300`）。分开是因为 baseline 的 300 题早就跑完了，而且消融、角色互换表和不拆解对照只用这 300 题：跑消融时加 `BENCHES="gaia browsecomp"`。300 题的行号在 `data/browsecomp_eval300_seed2027.json`，文件里没有解密后的题目。判分用 BrowseComp 官方的 grader 模板，模型是 DeepSeek（默认 `deepseek-v4-pro`，`--judge-model` 可改）。
- **SearchSwarm 不开思考**：三组 Planner 用同一段 prompt，都直接写计划，每轮生成上限都是 256 token，和训练时一致。
- **不拆解对照**（`--mode control`）：每一轮 Planner 照常写计划，只取它的行数 n，然后派 n 个 Worker 各自直接搜原题，步数上限相同；写 DONE 就不派。它只用于评估时的附加分析（论文附录），训练时不用。
- **推理时剪枝**：`--planner-model $OURS/planner --worker-model $OURS/worker --aggregator-model $MODEL --numbered-web-v2 --prune-threshold <阈值>`，预期单读分低于阈值的子任务不执行（每份计划至少留最高的一行）。读数是训练出来的，所以 Worker 模型要用我们的 checkpoint，规程也要和训练时一样。`result.json` 的 `greedy_cost` 里有每题实际执行的 Worker 数、工具调用数、每个 Worker 的步数和对话长度、各角色的生成 token 数。
- 搜索结果按请求内容缓存在 `$CACHE`，所有系统共用一个目录，同一个 query 看到的网页就是同一份，重跑不会再发请求。
- 解码是 greedy。v1 规程下可以用 `--samples 4` 另加 4 次采样（avg@4、pass@4）。
- **判分**同时最多发 4 个请求（`--judge-workers` 可改）。被限流（429）或者服务过载（503）时所有请求一起等，然后接着发，不算失败；一小时内一条回复都没有才停。每条回复立刻写进结果目录的 `judge_replies.jsonl`，中途停了再跑同一条命令，已经付过钱的回复直接从文件里读。

### 泄题过滤（一直打开，没有开关）

网上有很多别人公开的评测日志和解密题库，搜题目里的词会直接搜到原题，旁边大多就是答案。2026-12-31 跑的 966 题里，两组各有九成上下的题搜到了原题。所以联网工具拿到结果以后，先丢掉下面四种网页，再取前 3 条给 Worker，也只缓存过滤后的结果（`leaks.py`，接在 `tools.py` 里）：

- **地址在封禁名单里**：`data/leak_sources.txt`，Hugging Face 整站和镜像、r.jina.ai、57 个 GitHub 仓库、印了题目或解题过程的论文，以及地址里带 browsecomp 的。
- **正文里有题目**：含有 BrowseComp 1,266 题或 GAIA validation 165 题中某一题 30% 以上的 8 词片段，按接口返回的全文算。题目里引用的长原文不算，不然会删掉原文出处。一个网页有一段露了题，同一次搜索里它的其他段也丢掉。

- **讲这两个基准的**：提到 BrowseComp（不分大小写，中间可以有空格或连字符），或者提到 GAIA 又在讲大模型、智能体。Gaia 也是卫星、女神和环保组织的名字，所以单独出现不算。没有哪道题是问它们的，而这类网页常常把题目翻译过来或者换个说法印出来，按片段比对不上。
- **智能体的解题记录**：带 `<think>`、`<tool_call>`、`"model_answer":` 这类痕迹的日志和数据文件，逐步讲解一道例题的论文。这类网页往往有答案，却几乎没有题目原文。只是提到 LLM agent 不算，学者简历和会议论文目录里也会有，它们可能是证据。

打开网页时也用同样的四条规则。

`data/leak_questions.json` 里只有片段的编号，没有题目文字。两个文件和门槛对 v1、v2 和所有团队都一样，运行中不变。它们的版本号写进缓存的键和 `result.json` 的 `leak_filter`，所以旧缓存不会被读到，没有过滤的旧结果也不能和新结果放进同一张表。改了名单或门槛，所有团队都要重跑。

- **请求数**：每次搜索先要 20 条，过滤后不足 3 条才再要 50 条，这时多花一次请求。DeepSeek 按成功的请求数收费，和要几条无关。
- **统计**在 `tool_stats`：`searches_with_dropped_hits` 是有多少次搜索丢过东西，`dropped_hits_address`、`dropped_hits_question`、`dropped_hits_name`、`dropped_hits_log`、`dropped_hits_page` 是按哪条规则丢了多少条（`page` 是同一网页的其他段露了题），`dropped_pages` 是打开网页时丢的。
- **离线检查旧缓存**：`python -m rolemas.leaks scan <缓存目录> --out drops.jsonl`，逐个网页写出丢不丢、为什么、重合多少，不写题目文字。
- 在 2026-12-31 那次的缓存上试过：含有一道题一半以上文字的 5,473 个网页片段全部丢掉；按正文丢掉、又不在名单里的 15 个，都是把查询原样回显的搜索页。没有被丢的网页和任何题目的重合最高 29%，也是回显的搜索页，正当证据最高 14%。后来又把两次运行里所有「搜这道题时搜到、又含这道题答案」的网页过了一遍，补上了其中的解题记录，它们也写进了名单。只有答案、既没有题目文字也看不出是解题记录、又不在名单里的网页，这个过滤认不出来。

### v2 规程（论文用的，训练和评测都是它）

2026-12-25 那次 baseline 用的不是仓库里的规程，而是改过的一套，结果文件里写着 `"protocol": "numbered-web-v2"`，这里叫 v2。2027-01-02 定了论文用 v2：`scripts/` 里的评测默认就是它，训练只有它。更早的一套叫 v1，评测前面加上 `PROTOCOL=v1` 才会用。

直接运行 `python -m rolemas.evaluate` 时要自己加 `--numbered-web-v2`。key 和 v1 一样，只要 DeepSeek 的。提示词都在 `prompts.py`，只有 v2 才有的注明了 v2。

| | v1 | v2 |
|---|---|---|
| Planner 写计划 | 随便写，没有编号行就按结束处理 | 生成时逐 token 限制，只能写出编号行或 `DONE`（`plan_format.py`） |
| 一轮下来没有新发现 | 照常进入下一轮 | 告诉 Planner 没有新发现；连续两轮没有，或者又派了做过的任务，就另开一段对话，让它选 `DONE`，或者 `MORE` 加新的计划（`team.py: progress_note, stalled, review_messages`） |
| Worker 看到的搜索结果 | 用网址标记 | 用 `[1]`、`[2]` 编号，写 `<open>2</open>` 打开；编号在同一个 Worker 的多次搜索之间不变 |
| Worker 的提示词 | — | 多一段怎么用编号、怎么写引文 |

轮数、每轮 Worker 数、步数、长度上限、Aggregator、搜索服务、判分都不变。训练和评测只有两处不同：训练按概率抽样，评测取概率最大的；训练搜离线语料，评测搜真的网页，提示词里的那半句话（a fixed document collection / the web）也跟着不同。

- **打开网页**（`tools.py: NumberedDeepSeekTools.page`）：搜索结果自带正文就直接用；没有就用 DeepSeek 的 Fetch；Fetch 打不开的，再用 Search 找同一个网址。要换成别的服务，只改这一个方法。搜索和网页的缓存与 v1 通用。
- **不能混用**：同一张表里的团队要用同一套规程、同一个搜索服务。`$RESULTS` 里已经有别的规程或别的搜索跑出来的结果时，脚本会停下来；确实要混就加 `MIXED=1`，表格下面会写明哪些不能互相比。2026-12-25 那次的搜索走的是阿里百炼（记录在 `bailian-v2/`），和这里的 v2 也不是同一个搜索服务。
- v2 的评测只有 greedy，不能加 `--samples`、`--planner-thinking` 和 `--planner-max-new`；搜索可以是 DeepSeek 或离线语料（`--search corpus`），Tavily 没有接。
- 不拆解对照（`--mode control`）没有用 v2 跑过。对照里每一轮派的都是同一句话，v2 会把它当成重复任务，一轮没有新发现就去问 Planner 要不要停。

和那次作业的代码对比过：接同样的假搜索服务、用同样的模型，GAIA 和 BrowseComp 各两组，轨迹、得分和统计逐字相同。v1 的输出也和加入 v2 之前逐字相同。训练改成 v2 以后又对比过一次：v1 和 v2 的评测轨迹和 `ab3002e` 逐字相同。

### 结果文件

每次评测输出 `result.json`、`per_question.json` 和完整轨迹 `<bench>_greedy.jsonl`。`python scripts/collect_results.py results` 重新打印主表。

## 四、超参（论文引用这一节）

默认值在 `rolemas/config.py`，`configs/default.json` 是同一份（单测保证两边一致）。

| 含义 | 配置项 | 值 |
|---|---|---|
| 最多轮数 | `rounds` | 20 |
| 每多一轮的折扣 | `round_discount` | 0.97 |
| 每题根轨迹条数 G | `plans_per_question` | 4 |
| 每次下笔前分叉的概率（每条最多一次，最后一次下笔前必分） | `split_prob` | 0.5 |
| 每次更新的题数 | `questions_per_update` | 8 |
| 每次更新最多训练多少个 Worker（多了随机抽） | `train_workers` | 512 |
| 每轮计划最多行数 K_max | `max_lines` | 4 |
| Worker 工具调用上限（之后必须交报告） | `worker_tool_calls` | 19（即最多 20 步，和 WideSeek-R1 训练时子 agent 的 20 轮上限一致） |
| Worker 一条对话的长度上限（快到时提前交报告） | `max_seq_tokens` | 16,384 token |
| Planner 一条对话的长度上限（快到时结束工作） | `max_plan_tokens` | 24,576 token |
| 给 Planner 看的每份报告结论的长度 | `finding_words` | 60 词 |
| 每次搜索返回条数 / 每条显示词数 / 打开页面显示词数 | `search_topk` / `passage_words` / `open_words` | 3 / 120 / 400 |
| 每次工具返回最多显示的 token | `max_shown_tokens` | 800 |
| 生成上限（计划 / Worker 每步 / Aggregator） | `max_new_*` | 256 / 512 / 64 token |
| 采样温度、top-k（训练 rollout） | `temperature`、`top_k` | 1.0、20 |
| 计划的格式：每行正文最少多少 token；同一行不重复的短语长度；剩多少 token 以下不再开新行 | `plan_format.py` | 3；5；10 |
| GAE λ，折扣 γ | `gae_lambda`、`gamma` | 0.95、1.0 |
| 「实际贡献 − 交卷后读数」的权重 w | `terminal_weight` | 0.2 |
| 报告的贡献和什么比 | `worker_baseline` | `stop`：没有这份报告，这一轮结束就停 |
| 编造原文记的贡献 | `c_min` | −1 |
| 裁剪 ε，每批的优化步数 | `clip_eps`、`ppo_epochs` | 0.2、2 |
| 读数回归的损失权重 | `value_coef` | 0.5 |
| 读数用的两个保留 token | `readout_plus`、`readout_minus` | `<\|box_start\|>`、`<\|box_end\|>` |
| 要不要从成绩里扣 Worker 的运气（Planner 扣这一轮及以后的，Worker 扣后面各轮的） | `subtract_luck` | 扣（`false` 即 β = 0） |
| β 的热身 / 回归窗口 / 上限 | `beta_warmup`、`beta_window`、`beta_max` | 8 次更新 / 16 次更新 / 1 |
| 分桶数（第 1 轮和之后各轮分开，按预期单读分的分位数） | `n_buckets` | 4 |
| 判定漂移的门槛 | `drift_z`、`drift_min_count` | 均值超过 3 个标准误，且桶内至少 48 条子任务 |
| 漂移时 β 的缩小系数 | `beta_shrink` | 0.5 |
| λ、w 的热身 | `warmup_updates` | 8 次更新 |
| 更新次数、学习率、梯度裁剪 | `updates`、`lr`、`max_grad_norm` | 90、1e-6、1.0 |
| 只在不到 6 张卡时：Planner 的 LoRA 的 rank、alpha、学习率 | `lora_rank`、`lora_alpha`、`planner_lr` | 16（每个专家 2，即除以每个 token 用到的 8 个专家）、32、1e-5 |
| 初始模型 | `--planner-model`、`--worker-model` | Planner：SearchSwarm-30B-A3B；Worker：Qwen3-4B-Instruct-2507；都训练全部参数 |
| Aggregator | `--aggregator-model` | Qwen3-4B-Instruct-2507，冻结，greedy |
| 生成时 KV cache 的大小（Worker 和 Aggregator；Planner）；训练时一个 micro-batch 的大小 | `gen_tokens`、`planner_gen_tokens`、`train_tokens` | 200,000；100,000；16,384 token（只影响显存和速度） |
| 训练数据 | — | OpenResearcher 的 2,873 题，另留 64 题监控 |
| 训练时的检索 | `rolemas/corpus.py` | OpenResearcher 的 14,878,084 篇网页；Qwen3-Embedding-8B 的向量，取前 1,024 维，逐一比较 |
| GAIA 子集 | — | validation 无附件题，127 题，联网搜索 |
| BrowseComp | `--subset`、`--rest` | 主表全部 1,266 题；消融用固定的 300 题（种子 2027） |
| 判分 | — | DeepSeek（`deepseek-v4-pro`），BrowseComp 官方 grader 模板 |
| 搜索（评测） | `--search` | DeepSeek 的 [Search 和 Fetch 接口](https://api-docs.deepseek.com/guides/search/)；每条结果显示接口按 query 从网页里摘出的原文句子，最多 120 词 |

这些值是按已有 baseline 的设置和常用值定的，没有调过。要改用 `--set key=value` 或 `--config`。

## 五、消融开关

主实验用不到这一节。`configs/ablations/` 下每个文件对应一行消融，文件里的 `_comment` 写了含义。所有消融都从同样的两个初始模型出发：

| 文件 | 改了什么 |
|---|---|
| `shared_reward.json` | 各轮的 Planner 和 Worker 的每一步都拿同一个回报（MATPO、WideSeek-R1 的做法） |
| `report_level.json` | Planner 拿团队分；Worker 每份报告一个常见的留一贡献，各步共用（SHARP 的做法） |
| `no_luck_removal.json` | 不扣 Worker 的运气（β = 0，仍然计算和记录） |
| `no_bucket_calibration.json` | 不做分桶校准 |
| `first_round_stop.json` | 第 1 轮计划只看第 1 轮结束时的成绩 |
| `no_discount.json` | 多跑一轮不打折 |
| `no_split.json` | 不分叉，G = 6：第 2 轮起都和「在这一轮之前停下」比 |
| `worker_report_level.json` | Planner 用完整方法，Worker 只到报告级 |
| `leave_one_out.json` | 贡献改成常见的留一：在跑完的整条轨迹里拿掉这份报告，看最终成绩掉多少 |
| `terminal_weight_1.json` | w = 1，队友的运气全部进入 Worker 的 credit |
| `lambda_1.json` | λ = 1、w = 1，Worker credit 退化为 C − V[t] |
| `two_rounds.json` | 最多 2 轮。评测时也要带上：`EXTRA="--config configs/ablations/two_rounds.json"` |
| `single_round.json` | 只有 1 轮，G = 12。评测时也要带上 |

## 六、开销

开销大致和平均轮数成正比：每题 4 条根轨迹，分叉后多跑一条，平均 5 轮、每轮 4 个 Worker 时约 130 个 Worker；如果每条都跑满 20 轮，会到 600 个左右。每个 Worker 最多 20 步、16,384 token。credit 只多前向，不生成、不重跑搜索、不调判分模型：

- 团队成绩：每条轨迹每一轮之后 1 次 Aggregator 前向；报告的贡献：每份用来训练的、通过核查的报告 1 次，只读到它自己那一轮；单读分：每份通过核查的报告 1 次。相同的报告集合只算一次；同一条轨迹的各个集合开头大多相同，这一段只读一次（`policy.py: logprob` 的 `alike`）。
- 读数：每个 Worker 的整条对话 1 次前向，得到动手前的预期单读分和每一步之前的读数；交卷后的读数另有 1 次很短的前向。
- 训练：每段 Planner 对话和每个抽中的 Worker 对话各 1 次前向和反向，每批做 2 步优化。没有新发现时另开的对话很短，但之后重新打开的那一段要把以前的经过再读一遍，所以这样的轨迹在更新 Planner 时会多花一些。

`log.jsonl` 里的 `rounds`、`workers_run`、`steps`、`tokens`、`aggregator_passes`、`sec_generate`、`sec_credit`、`sec_update` 记录实际数量和耗时。

## 七、交回什么

每条曲线的 `config.json`、`log.jsonl`、`dev.jsonl`、`samples.jsonl`，每次评测的 `result.json`、`per_question.json` 和轨迹 jsonl，不要权重。失败或中途停止的种子也保留并注明。

## 八、目录

```text
rolemas/
  team.py         一轮接一轮的 Planner → Workers → Aggregator，分叉和轨迹记录
  planner_ca.py   Planner credit：同一局面内比较、扣 Worker 的运气、β、分桶校准（纯 Python）
  worker_ca.py    Worker credit：读数变化上的 GAE、读数的回归目标（纯 Python）
  credit.py       从执行完的轨迹到训练样本：团队成绩、报告的贡献、单读分、读数、两种 credit
  evidence.py     报告引文的逐字核查
  prompts.py      三个角色的 prompt、每一轮之后告诉 Planner 的话和读数用的问话
  sequences.py    对话按 token 保存；训练样本的格式
  policy.py       模型：前向打分、读数、裁剪目标的更新（torch）
  decoding.py     多轮生成和 KV cache（torch）
  plan_format.py  计划的格式：把 Planner 的生成限制成编号行、DONE 或 MORE，采样和更新共用（torch）
  experts.py      让 30B 的 MoE 层在逐 token 生成时快一些（torch）
  crew.py         多卡：把生成、打分、读数分给各个进程，再交换结果
  shards.py       多卡：全参数训练，权重、梯度和优化器状态切开放在所有卡上（torch）
  lora.py         不到 6 张卡时 Planner 的 LoRA（torch）
  train.py        训练入口        evaluate.py  评测入口
  leaks.py        泄题过滤：不让团队看到含基准题目的网页
  tools.py        联网搜索，离线检索的客户端    data.py  数据集      judge.py  判分
  corpus.py       训练时的离线检索：建索引、检索服务
  config.py       全部超参          runtime.py、policy_batches.py、stats.py  小工具
configs/          default.json 和消融配置
scripts/          run_main.sh（主实验一条命令）、run_baselines.sh（只跑两个 baseline）、download_assets.py、smoke.sh、run_train.sh、
                  run_eval.sh、collect_results.py、request_limit.py
tests/            CPU 单测（180 个，其中 38 个需要 torch）
bailian-v2/       2026-12-25 那次 baseline 作业的记录，现在用不到
```
