# RoleMAS：多智能体系统的角色解耦 credit assignment（主实验代码）

团队是 Planner → 并行 Worker → Aggregator，最多工作两轮：Planner 看完第一轮的报告后，可以再派一轮 Worker，也可以回复 DONE。每轮最多 4 个 Worker，每个 Worker 最多 20 步（19 次搜索或打开网页，再交报告）。

- **Planner** 从 WideSeek-R1-4b 出发，用我们的 Planner credit 继续训练。
- **Worker** 从 Qwen3-4B-Instruct-2507 出发，用我们的 Worker credit 训练。
- **Aggregator** 是一份冻结的 Qwen3-4B-Instruct-2507，不训练。所有对比的团队都用同一份，团队成绩也由它算。

这个仓库只放主实验：两种 credit 的训练，以及 GAIA / BrowseComp 上三组团队的对比评测。**跑实验只需要看第一节。**

**现状**

- 没有跑过任何实验，仓库里没有任何结果数字。
- 单测共 77 个，含依赖 torch 的 16 个，全部通过。
- 完整流程（训练、断点续跑、评测、冒烟脚本）只在 CPU 上用随机初始化的小模型跑通过。**没有在 GPU 上、也没有用真正的 4B 权重跑过**，显存和耗时都没有实测，Tavily 和 DeepSeek 的真实请求也没有发过。所以下面的脚本会先跑单测和冒烟测试，出错请把报错发回来。
- **之前拉过代码的请先 `git pull`**。2026-12-21 起包名是 `rolemas`（之前叫 `caesar`、`rolepo`），Worker 从最多 5 步放开到 20 步，扣运气的算法也改过。用更早的 commit 训练出来的结果和现在的论文对不上，也不能从它的存档续跑。权重、数据和 BM25 索引没有变，不用重新下载，继续 source 原来那份 `paths.sh` 就行。

## 一、跑主实验

需要一张 80 GB 的卡（显存更小的卡见下面第 4 步）、约 100 GB 内存（续跑读存档时另加约 48 GB）、约 230 GB 磁盘放存档，Python 3.10 或以上。这些是按参数量估算的，没有实测。

**1. 装环境**

```bash
git clone https://github.com/yo666666yo/caesar-mas-ca.git && cd caesar-mas-ca
pip install -r requirements.txt
```

**2. 下载模型和数据**（约 18 GB，加上本地建的 BM25 索引约 22 GB；断了重跑同一条命令，已完成的会跳过）

```bash
huggingface-cli login                              # 只有 GAIA 需要，先在它的页面上同意条款
python scripts/download_assets.py --root /data/rolemas
```

**3. 填 key**：评测要用 Tavily（联网搜索）和 DeepSeek（判分），训练不需要。可以直接 `export TAVILY_API_KEY`、`DEEPSEEK_API_KEY`，也可以把 key 放进权限 600 的文件，像下面这样只给路径。

**4. 一条命令跑完**

```bash
source /data/rolemas/paths.sh
export TAVILY_KEY_FILE=... DEEPSEEK_KEY_FILE=...
nohup bash scripts/run_main.sh 0 > main.log 2>&1 &         # 0 是卡号
```

它依次做三件事：单测和冒烟测试（只做一次），训练我们的团队，在 GAIA 和 BrowseComp 上评测三个团队并打印主表。中途断了就再跑同一条命令，做完的部分会跳过，训练从最近的存档接着跑。

- **只有训练机没有网**：先 `TRAIN_ONLY=1 bash scripts/run_main.sh 0`，再到能联网的机器上跑评测（第三节）。
- **显存不到 80 GB**：加 `EXTRA="--set gen_tokens=60000"`。这个数是生成时 KV cache 最多放多少 token，每个约 0.15 MB；生成时显存不够会自动调小再继续，不会中断。
- **换种子**：`SEED=2 bash scripts/run_main.sh 0`。
- **有第二张卡**：两个不用训练的团队可以同时先评测，`SYSTEMS="qwen3 wideseek" MODES=decompose bash scripts/run_eval.sh 1`，结果放在同一个目录，主脚本会跳过它们。

**5. 请先看训练的第一步**。`runs/rolemas_s1.out` 在第一次更新后会打印类似下面的几行，请发回来：

```text
  384 Workers: 平均几步（90% 在几步以内，最长几步）；对话平均多少 token（90% 在多少以内，最长多少）
  told to hand in: 因为次数用完、因为快到长度上限而被要求交报告的比例；被截断的回复数
  generation / credit / update 各用多少秒，显存峰值，剩下的更新大约还要几小时
```

如果多数 Worker 都是次数用完才交报告，或者预计时间太长，先停下来告诉我们。

**评测的搜索费用**：每题最多 2 轮 × 4 个 Worker × 19 次 = 152 次 Tavily 请求，实际次数取决于模型，见每次评测 `result.json` 里的 `tool_calls_per_question`。想先估一下，就用一个团队跑 12 题：`RESULTS=$PWD/results_try EXTRA="--limit 12" SYSTEMS=qwen3 MODES=decompose bash scripts/run_eval.sh 0`。搜索结果按请求缓存在 `$CACHE`，三个团队共用，重跑不会再发请求。

### 下载的内容

`download_assets.py` 下载全部模型和数据，固定训练题划分，并在本地建好 BM25 索引。只训练的话用 `--only base wideseek bcp corpus index`。

| 内容 | 下载地址 | 大小 | 环境变量 |
|---|---|---|---|
| Worker 的初始权重，也是冻结的 Aggregator：Qwen3-4B-Instruct-2507 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 （[ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3-4B-Instruct-2507)） | 8.1 GB | `MODEL` |
| Planner 的初始权重 WideSeek-R1-4b | https://huggingface.co/RLinf/WideSeek-R1-4b | 8.1 GB | `WIDESEEK` |
| 题目 BrowseComp-Plus（830 题，加密） | https://huggingface.co/datasets/Tevatron/browsecomp-plus | 只取题目列，很小 | `BCP` |
| BM25 语料（100,195 篇） | https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus | 1.8 GB | `BCP/corpus` |
| BM25 索引 | 用上面的语料在本地建，见下 | 约 4 GB | `INDEX` |
| GAIA validation | https://huggingface.co/datasets/gaia-benchmark/GAIA （需同意条款；或加 `--gaia-source modelscope`） | 0.1 MB | `GAIA` |
| BrowseComp 原版（加密 CSV） | https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv | 1.2 MB | `BC_CSV` |
| **Ours 的权重** | **还没有**，要先训练，产物在 `runs/rolemas_s1/final_model/planner` 和 `.../worker` | | `OURS` |

- **BM25**：检索用 `bm25s`，不需要 Java 或 Elasticsearch。单独重建：`python -m rolemas.tools build --corpus $BCP/corpus --out $INDEX`；试查：`python -m rolemas.tools query --index $INDEX "christopher nolan"`。在 1/7 的语料（14,314 篇）上实测建索引 17 秒、内存 2.6 GB，按比例估计全量几分钟、约 18 GB 内存。官方的 [browsecomp-plus-indexes](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes) 是 Lucene 格式，这里用不了。
- **训练题划分**：公开数据只有一个 830 题的 split，所以固定切成 747 训练 / 83 测试，题号在 `data/bcp_split_seed2027.json`。它和实验室服务器上 `browsecomp-plus-echo` 的划分题数相同、题目不同，**不要混用**：BrowseComp 的 300 题是按这份划分排除训练题的，混用时评测会报错退出。
- **访问不了 huggingface.co** 时，先 `export HF_ENDPOINT=https://hf-mirror.com`（这条没有实测）。

**key 只从环境变量读**，不出现在命令行参数、日志或仓库里；`.env` 已经在 `.gitignore` 里，`.env.example` 只有变量名。

## 二、方法和代码的对应

一道题的采样是一棵两层的树：Planner 写 G = 4 份第一轮计划，每份执行一次；每份第一轮的结果上再写 B = 2 份第二轮计划，各执行一次。同一份第一轮的两份续写共用第一轮的报告，不会重跑。

| 方法 | 在哪里 |
|---|---|
| 两轮流程、分叉、DONE、`(uses report N)` 标记 | `team.py: run_team, plan_first, plan_second` |
| 团队成绩 = 冻结的 Aggregator 给参考答案的概率，只做前向 | `credit.py: Scorer` |
| 第一轮计划和同题其他第一轮计划比，看续写之后的最终成绩；第二轮计划和同一份第一轮结果上的另一份续写比 | `planner_ca.py: plan_credits` |
| 扣掉 Worker 的运气：校正成绩 = 最终成绩 − β·Σ(单读分 − 预期单读分)。单读分（论文的 S_k）= Aggregator 只读这一份报告时给参考答案的概率，直接算；预期单读分（Ŝ_k）= Worker 模型在动手前的读数，要学 | `credit.py: alone_key` 和第 4 步，`team.py: alone_read`，`planner_ca.py: first_round_parts` |
| β 用历史批次回归估计，两轮共用一个 | `planner_ca.py: BetaEstimator`（题内居中后的最小二乘，只用过去的批） |
| 按子任务类型检查「单读分 − 预期」的均值，偏了就重新校准预期并调小 β | `planner_ca.py: BucketCalibrator`（类型 = 轮次 × 预期单读分的分位数桶） |
| 留一贡献：拿掉报告后答对概率掉多少；第一轮的报告连同注明接着它做的第二轮报告一起拿掉 | `credit.py: left_out` 和第 1 步 |
| 读数 = 两个保留 token 的 logit 之差，和 Worker 共用参数，不设 critic。Worker 的逐步 credit 用每步之前和交卷后的读数，它们预测的是留一贡献 | `policy.py: read, _readout` |
| 读数看得到计划；Worker 行动只看原题和自己的子任务 | `prompts.py: read_message`，`team.py: step_reads` |
| 一个 Worker 的整条轨迹只前向一次：所有步的训练和所有读数都在这一次里 | `sequences.py: Sample`，`policy.py: _pack, read, update` |
| 生成时保留 KV cache，每一步只读新内容 | `decoding.py` |
| 必须附原文，编造原文记最低分 | `evidence.py`，`worker_ca.py: worker_credit` |
| 每步 credit 用 GAE，裁剪目标，一步内 token 共用 credit；「实际贡献 − 交卷后读数」按小权重计入 | `worker_ca.py: step_advantages`，`policy.py: update` |
| 起点读数低的子任务在推理时剪掉 | `evaluate.py: prune`，`--prune-threshold` |

实现细节：

1. **第二轮接着第一轮的对话写。** Planner 能看到自己的第一轮计划、通过核查的报告正文、其余各行没有报告的原因，以及 Aggregator 根据第一轮报告写的当前答案；看不到 Worker 的搜索过程。回复里没有任何编号行就按 DONE 处理，不是恰好 `DONE` 的记为 malformed。第一轮不能 DONE，没有编号行时退回一个 Worker 搜原题。
2. **第二轮的 Worker 也只看原题和自己那一行**，需要的已知事实由 Planner 写进子任务。接着第 N 份报告做的行，行末写 `(uses report N)`。这个标记在发给 Worker、Aggregator 和读数之前都会去掉，只用来算第 N 份报告的贡献，不影响 Planner 自己的 credit。标记指向没给 Planner 看过的报告时忽略，并记在 `invalid_uses`。
3. **DONE 是一份普通的计划**，它的最终成绩就是第一轮结束时的成绩，和同一局面下继续派人的那份直接比。停不停、派几个 Worker，本身都不奖不罚。
4. **第二轮的样本权重是 1/B。** 一条轨迹只有一个第一轮和一份续写，采样时每个第一轮接了 B 份，所以第二轮的 Planner 样本和 Worker 步都按 1/B 计。这样两轮的 Planner credit 合起来是最终成绩的无偏梯度，`tests/test_planner_ca.py` 在一个小问题上穷举所有结果核对过。
5. **credit 只用整批的一个标准差缩放**，不按题、不按轮、不按组除。
6. **读数的问话不进入 Worker 的上下文。** 每一步之前，在 Worker 当前的对话后面接一段「计划 + 你在第 k 行」，读完就丢，动作仍然从不带这段话的上下文生成。实现上，这些问话都接在整条对话的后面，用注意力掩码让每一段只看得到它该看的那部分对话，互相看不到，位置编号也从分叉处接着数，所以结果和一段一段单独算完全一样（`tests/test_policy_torch.py` 逐个核对过读数和梯度），但 20 步只要一次前向。交卷后的读数用另一段短对话：题目、子任务、交上来的报告，不带搜索历史。
7. **扣运气的那一项和 Worker 的读数是两套。** 单读分由冻结的 Aggregator 直接算：只给它这一份报告，不写是第几轮的，算它给参考答案的概率；被丢弃的报告取没有任何报告时的成绩，不是 0。预期单读分是 Worker 模型动手前另读的一次（`prompts.py: READ_ALONE`），只看原题和子任务，回归目标就是单读分；不能拿逐步 credit 的起点读数代替，那个预测的是留一贡献。**`subtract_luck` 是手动开关**：`false` 时 β = 0，运气留在成绩里，两个分照样算、照样记，读数也照样训练，之后随时可以打开。要不要开，先看日志里的 `expected_vs_alone`（预期和实际单读分的相关）和 `calibration`：β 是拿单读分回归出来的，预期学得不好时 β 不会自己变小，这时 Planner 派得好的一部分功劳会被当成运气扣掉。
8. **证据核查三种结果。** 报告里 `Evidence: "..."` 的引文都能在这个 Worker 看到过的检索结果里逐字找到，才交给 Aggregator 和 Planner。有引文对不上（编造）：报告丢弃，这个 Worker 的 credit 按贡献 −1、权重 1 计算。没有任何引文：报告丢弃，贡献记 0。被丢弃的报告交卷后读数直接取 0。读数的回归目标始终是实际贡献，所以 −1 的罚分不会进入读数，也不会进入 Planner 的校正成绩。
9. **Aggregator 总是 greedy**，训练时也是，不给成绩带来额外的随机性。它的权重不更新，也不存进 `final_model`。
10. **采样和更新用同一个分布、同一串 token**：去掉两个保留 token，除以温度，再做 top-k 截断（`policy.py: _sampling_logits`、`_top_k_mask`）。对话从头到尾按 token 保存，模型写的是什么、看到的是什么，训练时就是什么，不会解码后重新编码；只有模型真的采样到结束符时才训练它，到长度上限被截断的回复不补。第二步优化沿用采样时的 top-k 集合。
11. **前 8 次更新是热身**：β = 0；Worker 的 λ 和 w 从 1 线性降到设定值（读数还没训练时用 C − V[t]，对任意读数都无偏）。
12. **所有 Planner 都不开思考**，直接写计划，三组的写法和 token 上限一致。
13. **步数和长度的上限。** 每个 Worker 最多 19 次工具调用，用完后要求它交报告。对话快到 16,384 token 时也会提前要求交报告，所以每条对话都能完整地拿来训练，不会被跳过。每次工具返回最多显示 800 token（英文网页一般到不了，防的是没有空格的长文本）。
14. **没有换报告。** 第二轮的计划依赖第一轮的报告，兄弟计划之间换不了；第一轮单独换，离线验证也没过门槛。

设计稿没写、实现时定下来的三处：两轮的分桶校准分开做（第 1 张表），因为 Planner 在第二轮可以选 DONE，这一轮读数的整体偏差会直接影响它停不停；第二轮样本的权重 1/B（第 4 条）；Planner 在第一轮的 prompt 里就知道后面可能还有一轮，可以先查后面要用的东西。

## 三、分步运行

`run_main.sh` 做的事都可以单独跑。先 `source /data/rolemas/paths.sh`。

### 冒烟测试

```bash
python -m unittest discover -s tests -t .          # 77 个单测，十几秒，不下载东西
bash scripts/smoke.sh 0
```

`smoke.sh` 全程离线、不需要 key，A100 上预计半小时以内：2 次更新（每次 2 题 × 2 份第一轮计划 × 2 份续写，中间存一次状态），然后在 4 道 BrowseComp-Plus 测试题上各做一次按计划执行、不拆解对照和按起点读数剪枝的评测。最后打印 `smoke test passed`。

**请留意两个数**，脚本在它们不正常时会打印 NOTE，请把数字和 `samples.jsonl` 里的几条回复发回来：

- `malformed`：第二轮的回复既不是 DONE 也没有编号行的比例，高于 0.3 说明 Planner 没看懂第二轮的格式。
- `uses`：第二轮各行里写了 `(uses report N)` 的比例，低于 0.2 时给后一轮铺路的报告会被低估。

### 训练

```bash
bash scripts/run_train.sh 0 "1 2 3" &          # 0 号卡，种子 1、2、3 依次跑
```

等价的单条命令：

```bash
python -m rolemas.train --planner-model $WIDESEEK --worker-model $MODEL --out runs/rolemas_s1 --seed 1 \
    --train-kind bcp --train-data $BCP --search bm25 --index $INDEX --offload
```

Aggregator 默认用 `--worker-model` 那份权重另外加载一份，要换就加 `--aggregator-model`。

- 默认每条曲线 90 次更新，每次 8 题，每题 4 份第一轮计划、各接 2 份续写，Worker 每题最多执行 4×4 + 8×4 = 48 次。Planner 和 Worker 都是全参训练（不用 LoRA），lr 1e-6。`--offload` 把 fp32 主权重和 AdamW 状态放在 CPU，GPU 上放三个 bf16 模型，权重约 24 GB；生成时另有 KV cache，最多约 30 GB（`gen_tokens` 控制）；训练时另有一份约 8 GB 的梯度和激活。
- **按参数量估算的资源（没有实测）**：CPU 内存每个训练的模型约 48 GB，两个约 97 GB，续跑时读存档还要再多约 48 GB；存档每个模型约 56 GB，写新存档时新旧并存，磁盘请留约 230 GB。不需要续跑就加 `--set save_every=0`。
- 断了重跑同一条命令：每 10 次更新存一次完整状态（两个模型、优化器、β 的历史、分桶校准），从存档续跑。某个模型出现非有限的损失或梯度时只跳过它这一次更新；连续三次更新都有这种情况就停止并写 `stopped.json`。
- 训练用 BrowseComp-Plus 的 747 道训练题和本地 BM25。83 道测试题每 30 次更新用规则判分看一次（`dev.jsonl`），只是监控，不用来挑 checkpoint。
- 消融：`NAME=no_branching EXTRA="--config configs/ablations/no_branching.json" bash scripts/run_train.sh 1 "1 2 3"`，配置见第五节。

每条曲线的输出在 `runs/<name>_s<seed>/`：`config.json`、`log.jsonl`（每次更新的最终成绩和第一轮成绩、DONE 比例、β、分桶校准、报告的核查结果、读数和实际贡献的相关、预期和实际单读分的相关、Worker 的步数和对话长度、token 和耗时）、`dev.jsonl`、`samples.jsonl`（每 5 次更新存一份第一轮计划和它的两份续写，含每一步的读数和 credit）、`final_model/planner` 和 `final_model/worker`。

### 评测（主实验三组）

三个系统用同样的两轮流程、同样的 prompt 和上限、同一个冻结的 Aggregator（`$MODEL`）：

| 系统 | Planner | Worker |
|---|---|---|
| `qwen3` | 基座 Qwen3-4B（`$MODEL`） | 基座 Qwen3-4B（`$MODEL`） |
| `wideseek` | WideSeek-R1-4b（`$WIDESEEK`） | 基座 Qwen3-4B（`$MODEL`） |
| `ours` | WideSeek-R1-4b 经我们的 Planner credit 训练后（`$OURS/planner`） | Qwen3-4B 经我们的 Worker credit 训练后（`$OURS/worker`） |

`ours` 就是 `wideseek` 这一组再经过我们的训练，所以这两行的差别来自训练；训练里 credit 规则本身的作用，要看用同样初始模型、同样数据的消融（第五节的 `shared_reward`）。

要分清两种角色各贡献多少，再跑 `SYSTEMS="ours_planner ours_worker" bash scripts/run_eval.sh 0`，对应论文的角色互换表：`ours_planner` 是训练后的 Planner 配基座 Worker，`ours_worker` 是原版 WideSeek Planner 配训练后的 Worker。

```bash
source /data/rolemas/paths.sh
export OURS=$PWD/runs/rolemas_s1/final_model
export TAVILY_KEY_FILE=... DEEPSEEK_KEY_FILE=...        # 或者直接 export 两个 key

# BrowseComp 的 300 题已经固定在 data/browsecomp_eval300_seed2027.json 里，不用再抽

bash scripts/run_eval.sh 0        # 3 个系统 × 2 个基准 ×（按计划执行 + 不拆解对照），最后打印主表
```

单条命令的写法见 `python -m rolemas.evaluate -h`。几点说明：

- **第二轮带来多少**：第一轮结束时的答案也会判分（`greedy_first_round_accuracy`），`greedy_second_round` 里有派第二轮的题的比例，以及由错改对、由对改错的题数。`collect_results.py` 会打印每个系统第一轮之后和最终的准确率。
- **GAIA**：validation 里没有附件的 127 题（Level 1/2/3 为 42/66/19），Tavily 联网搜索，分 Level 报告。主指标是 DeepSeek 判分，同时保留 GAIA 官方的 quasi-exact match（`greedy_accuracy_rule`）。
- **BrowseComp**：原版 1,266 题里随机取 300 题，种子 2027。BrowseComp-Plus 的 830 题全部来自 BrowseComp，所以先去掉 747 道训练题，再从剩下的 519 题里抽，去掉了多少题记在 JSON 的 `excluded_as_training_overlap` 里。抽取用 `sha256("<seed>:<行号>")` 排序，不依赖 Python 版本。JSON 里只有种子和官方 CSV 的行号，没有解密后的题目。判分用 BrowseComp 官方的 grader 模板，模型是 DeepSeek（默认 `deepseek-v4-pro`，`--judge-model` 可改）。
- **WideSeek-R1-4b 不开思考**：三组 Planner 用同一段 prompt，都直接写计划，生成上限都是第一轮 192、第二轮 256 token，和训练时一致。审稿人可能会问原版 WideSeek 开思考会不会更好，想补这一行就跑 `SYSTEMS=wideseek_think MODES=decompose bash scripts/run_eval.sh 0`（每轮思考加计划最多 1024 token）。
- **不拆解对照**（`--mode control`）：每一轮 Planner 照常写计划，只取它的行数 n，然后派 n 个 Worker 各自直接搜原题，步数上限相同；写 DONE 就不派。它只用于评估时的附加分析（论文附录），训练时不用。
- **推理时剪枝**：`--planner-model $OURS/planner --worker-model $OURS/worker --aggregator-model $MODEL --prune-threshold <阈值>`，起点读数低于阈值的子任务不执行（每份计划至少留读数最高的一行）。读数是训练出来的，所以 Worker 模型要用我们的 checkpoint。`result.json` 的 `greedy_cost` 里有每题实际执行的 Worker 数、工具调用数、每个 Worker 的步数和对话长度、各角色的生成 token 数。
- 搜索结果按请求内容缓存在 `$CACHE`，所有系统共用一个目录，同一个 query 看到的网页就是同一份，重跑不会再发请求。
- 解码是 greedy；`--samples 4` 另加 4 次采样（avg@4、pass@4）。

每次评测输出 `result.json`、`per_question.json` 和完整轨迹 `<bench>_greedy.jsonl`。`python scripts/collect_results.py results` 重新打印主表。

## 四、超参（论文引用这一节）

默认值在 `rolemas/config.py`，`configs/default.json` 是同一份（单测保证两边一致）。

| 含义 | 配置项 | 值 |
|---|---|---|
| 最多轮数 | `rounds` | 2 |
| 每题第一轮计划份数 G | `plans_per_question` | 4 |
| 每份第一轮结果的续写份数 B | `branches` | 2 |
| 每次更新的题数 | `questions_per_update` | 8 |
| 每轮计划最多行数 K_max | `max_lines` | 4 |
| Worker 工具调用上限（之后必须交报告） | `worker_tool_calls` | 19（即最多 20 步，和 WideSeek-R1 训练时子 agent 的 20 轮上限一致） |
| Worker 一条对话的长度上限（快到时提前交报告） | `max_seq_tokens` | 16,384 token |
| 每次搜索返回条数 / 每条显示词数 / 打开页面显示词数 | `search_topk` / `passage_words` / `open_words` | 3 / 120 / 400 |
| 每次工具返回最多显示的 token | `max_shown_tokens` | 800 |
| 生成上限（第一轮计划 / 第二轮计划 / Worker 每步 / Aggregator） | `max_new_*` | 192 / 256 / 512 / 64 token |
| 采样温度、top-k（训练 rollout） | `temperature`、`top_k` | 1.0、20 |
| GAE λ，折扣 γ | `gae_lambda`、`gamma` | 0.95、1.0 |
| 「实际贡献 − 交卷后读数」的权重 w | `terminal_weight` | 0.2 |
| 编造原文记的贡献 | `c_min` | −1 |
| 裁剪 ε，每批的优化步数 | `clip_eps`、`ppo_epochs` | 0.2、2 |
| 读数回归的损失权重 | `value_coef` | 0.5 |
| 读数用的两个保留 token | `readout_plus`、`readout_minus` | `<\|box_start\|>`、`<\|box_end\|>` |
| 要不要从 Planner 的成绩里扣 Worker 的运气 | `subtract_luck` | 扣（`false` 即 β = 0） |
| β 的热身 / 回归窗口 / 上限 | `beta_warmup`、`beta_window`、`beta_max` | 8 次更新 / 16 次更新 / 1 |
| 每轮的分桶数（按预期单读分的分位数） | `n_buckets` | 4 |
| 判定漂移的门槛 | `drift_z`、`drift_min_count` | 均值超过 3 个标准误，且桶内至少 48 条子任务 |
| 漂移时 β 的缩小系数 | `beta_shrink` | 0.5 |
| λ、w 的热身 | `warmup_updates` | 8 次更新 |
| 更新次数、学习率、梯度裁剪 | `updates`、`lr`、`max_grad_norm` | 90、1e-6、1.0 |
| 初始模型 | `--planner-model`、`--worker-model` | Planner：WideSeek-R1-4b；Worker：Qwen3-4B-Instruct-2507。两个都训练全部参数 |
| Aggregator | `--aggregator-model` | Qwen3-4B-Instruct-2507，冻结，greedy |
| 生成时 KV cache 的大小；训练时一个 micro-batch 的大小 | `gen_tokens`、`train_tokens` | 200,000；16,384 token（只影响显存和速度） |
| 训练数据 | — | BrowseComp-Plus 训练集 747 题，本地 BM25（语料 100,195 篇） |
| GAIA 子集 | — | validation 无附件题，127 题，联网搜索 |
| BrowseComp 子集 | `--n`、`--subset-seed` | 300 题，种子 2027，先排除训练题 |
| 判分 | — | DeepSeek（`deepseek-v4-pro`），BrowseComp 官方 grader 模板 |
| 搜索 | — | Tavily `search`（basic）和 `extract` |

这些值是按已有 baseline 的设置和常用值定的，没有调过。要改用 `--set key=value` 或 `--config`。

## 五、消融开关

主实验用不到这一节。`configs/ablations/` 下每个文件对应一行消融，文件里的 `_comment` 写了含义。所有消融都从同样的两个初始模型出发：

| 文件 | 改了什么 |
|---|---|
| `shared_reward.json` | 两轮的 Planner 和 Worker 的每一步都拿同一个团队分（MATPO、WideSeek-R1 的做法） |
| `report_level.json` | Planner 拿团队分；Worker 每份报告一个留一贡献，各步共用（SHARP 的粒度） |
| `no_luck_removal.json` | 不扣 Worker 的运气（β = 0，仍然计算和记录） |
| `no_bucket_calibration.json` | 不做分桶校准 |
| `first_round_stop.json` | 第一轮计划只看第一轮结束时的成绩 |
| `no_branching.json` | 不分叉：G = 8，每份只接一份续写，第二轮计划和「停在第一轮」比 |
| `worker_report_level.json` | Planner 用完整方法，Worker 只到报告级 |
| `keep_dependents.json` | 拿掉第一轮的报告时，不连带拿掉接着它做的第二轮报告 |
| `terminal_weight_1.json` | w = 1，队友的运气全部进入 Worker 的 credit |
| `lambda_1.json` | λ = 1、w = 1，Worker credit 退化为 C − V[t] |
| `single_round.json` | 只有一轮，G = 12，Worker 执行次数和两轮相同（48 次）。评测时也要带上：`EXTRA="--config configs/ablations/single_round.json"` |

## 六、开销

每题最多执行 G×4 + G×B×4 = 48 个 Worker，每个最多 20 步、16,384 token。credit 只多前向，不生成、不重跑搜索、不调判分模型：

- 团队成绩：每份第一轮结果 1 次、每条轨迹的最终报告集合 1 次 Aggregator 前向；留一贡献：每条轨迹里每份通过核查的报告 1 次；单读分：每份通过核查的报告 1 次。相同的报告集合只算一次。
- 读数：每个 Worker 的整条对话 1 次前向，得到动手前的预期单读分和每一步之前的读数；交卷后的读数另有 1 次很短的前向。
- 训练：每个 Worker 的整条对话 1 次前向和反向，每批做 2 步优化。对话从 5 步变成 20 步时，开销按长度线性增长，不再按步数的平方增长。

`log.jsonl` 里的 `workers_run`、`steps`、`tokens`、`aggregator_passes`、`sec_generate`、`sec_credit`、`sec_update` 记录实际数量和耗时。

## 七、交回什么

每条曲线的 `config.json`、`log.jsonl`、`dev.jsonl`、`samples.jsonl`，每次评测的 `result.json`、`per_question.json` 和轨迹 jsonl，不要权重。失败或中途停止的种子也保留并注明。

## 八、目录

```text
rolemas/
  team.py         两轮 Planner → Workers → Aggregator 的编排、分叉和轨迹记录
  planner_ca.py   Planner credit：同一局面内比较、扣 Worker 的运气、β、分桶校准（纯 Python）
  worker_ca.py    Worker credit：读数变化上的 GAE、读数的回归目标（纯 Python）
  credit.py       从执行完的轨迹到训练样本：团队成绩、留一贡献、单读分、读数、两种 credit
  evidence.py     报告引文的逐字核查
  prompts.py      三个角色的 prompt、第二轮的对话和读数用的那段话
  sequences.py    对话按 token 保存；训练样本的格式
  policy.py       模型：前向打分、读数、裁剪目标的更新（torch）
  decoding.py     多轮生成和 KV cache（torch）
  train.py        训练入口        evaluate.py  评测入口
  tools.py        Tavily 搜索 / 本地 BM25      data.py  数据集      judge.py  判分
  config.py       全部超参
configs/          default.json 和消融配置
scripts/          run_main.sh（主实验一条命令）、download_assets.py、smoke.sh、run_train.sh、run_eval.sh、
                  prepare_browsecomp.py、collect_results.py
tests/            CPU 单测（77 个，其中 16 个需要 torch）
```
