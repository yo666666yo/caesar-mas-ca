# CAESAR：搜索团队的角色解耦 credit assignment（主实验代码）

CAESAR = **C**redit **A**ssignment for **E**ach **S**earch **A**gent's **R**ole。团队结构是 Planner → 并行 Worker → Aggregator，一共两个模型：**Planner 从 WideSeek-R1-4b 出发继续训练**；Worker 和 Aggregator 共用另一个模型，从 Qwen3-4B-Instruct-2507 出发，靠 prompt 区分。这个仓库只放主实验：按 `初步idea.md` 实现 Planner CA 和 Worker CA 的训练，以及 GAIA / BrowseComp 上三组团队的对比评测。

**现状（先读这一段）**

- 没有跑过任何实验，仓库里没有任何结果数字。
- 不依赖模型的部分（两种 credit 的计算、换报告的 Metropolis 采样、β 和分桶校准、团队编排、证据核查、数据和判分）有 CPU 单测，全部通过：`python -m unittest discover -s tests -t .`（共 73 个，含依赖 torch 的 14 个）
- 依赖 torch 的部分（`policy.py`、`train.py`、`evaluate.py`）只在 CPU 上用随机初始化的小模型跑通过：两个模型各自更新、中断后续跑（和不中断的结果逐位相同）、评测，以及 `scripts/smoke.sh` 本身。**没有在 GPU 上、也没有用真正的 4B 权重跑过**，显存和耗时都没有实测，Tavily 和 DeepSeek 的真实请求也没有发过。所以拿到 A100 后请先跑第三节的冒烟测试，出错把报错发回来。

## 一、方法和代码的对应

| idea 里的一句话 | 在哪里 |
|---|---|
| Planner 直接写 G 份计划，每份执行一次 | `train.py`（`plans_per_question`），`team.py` |
| 团队成绩 = Aggregator 给参考答案的概率，只做前向 | `credit.py: Scorer` |
| 读数差：交卷后读数 − 开工前读数；校正成绩 = 团队成绩 − β·Σ读数差 | `planner_ca.py: planner_diff, corrected_score` |
| β 用历史批次回归估计 | `planner_ca.py: BetaEstimator`（题内居中后的最小二乘，只用过去的批） |
| 按子任务类型检查读数差均值，偏了就重新校准起点读数并调小 β | `planner_ca.py: BucketCalibrator`（类型 = 起点读数的分位数桶） |
| 兄弟计划同位置的（子任务, 报告）对调，Aggregator 重读，用该搭配下的读数差 | `planner_ca.py: SwapChain, run_chains`，`credit.py: y_fn` |
| credit = 自己的校正成绩 − 同组其余 G−1 份的平均；整份计划的 token（含停笔）共用 | `planner_ca.py: group_relative`；计划概率含结束符 |
| 按含停笔的联合概率对各搭配加权 | `run_chains` 的 Metropolis 接受率（见下面第 6 条说明） |
| 留一贡献：拿掉报告后答对概率掉多少 | `credit.py` 第 1 步 |
| 每步之前读数 = 两个保留 token 的 logit 之差，和策略共用参数，不设 critic | `policy.py: read, _readout` |
| 读数看得到原题和整份计划；Worker 行动只看原题和自己的子任务 | `prompts.py: READ_SUFFIX`，`team.py: step_read_contexts` |
| 必须附原文，编造原文记最低分 | `evidence.py`，`worker_ca.py: worker_credit` |
| 每步 credit 用 GAE，PPO 裁剪，一步内 token 共用 credit | `worker_ca.py: step_advantages`，`policy.py: update` |
| 「实际贡献 − 交卷后读数」按小权重计入 | `terminal_weight`（w = 0.2） |
| 起点读数接近 0 的子任务在推理时剪掉 | `evaluate.py: prune`，`--prune-threshold` |
| 评估时做不拆解对照：同样数量的 Worker、同样步数、直接拿原题 | `evaluate.py --mode control` |

实现时定下来的几处细节，和 idea 文件的字面有出入的地方都在这里：

1. **读数是多做一次前向得到的。** idea 要求读数看到整份计划，换报告又要求 Worker 行动时看不到别的行。所以读数时在 Worker 当前上下文后面拼一段「整份计划 + 你在第 k 行」的后缀（`READ_SUFFIX`），读完就丢，动作仍然从不带后缀的上下文生成。参数完全共享，没有 critic 网络，但它不是和动作同一次前向。可以用 KV cache 复用前缀来省掉大部分开销，目前没有做。
2. **交卷后的读数用短上下文**：题目、子任务、交上来的报告、计划后缀，不带搜索历史。这样在每种搭配下重读才便宜。
3. **证据核查三种结果。** 报告里 `Evidence: "..."` 的引文都能在这个 Worker 看到过的检索结果里逐字找到，才交给 Aggregator。有引文对不上（编造）：报告丢弃，这个 Worker 的 credit 按贡献 −1、权重 1 计算。没有任何引文：报告丢弃，贡献记 0。被丢弃的报告交卷后读数直接取 0（它对团队成绩的影响确知为 0）。读数的回归目标始终是实际贡献，所以 −1 的罚分不会进入读数，也不会进入 Planner 的校正成绩。
4. **Aggregator 不单独训练**，它和 Worker 共用一个模型。
5. **采样、重组打分和 PPO 更新用同一个分布**：去掉两个保留 token，除以温度，再做 top-k 截断（`policy.py: _sampling_logits`、`_top_k_mask`）。训练直接用采样时的原始 token，只有模型真的采样到结束符时才把它算进概率；到长度上限被截断的输出不补结束符。PPO 第二步沿用采样时的 top-k 集合。
   Planner 采样出的 token 恰好等于规范写法（`1. ...\n2. ...` 加结束符）的计划才参与对调；写法不同或被截断的计划不参与对调，按原始 token 训练。这样接受率里的概率都是准确的。参与对调的比例记在 `log.jsonl` 的 `plan_canonical`，**如果它很低，换报告就几乎不起作用**，跑起来后请先看这个数。
6. **「按联合概率加权」用 Metropolis 实现。** G = 8 时所有搭配枚举不完。从实际执行的搭配出发，每步随机挑一个位置和两份计划对调，按对调前后联合概率之比接受；实际搭配本身就是这个分布的一个精确样本，所以不需要 burn-in，对走过的 M+1 个状态取平均就是无偏估计。单测 `test_chain_matches_exact_joint_probability_weighting` 拿它和穷举加权对过。
7. **credit 记在对调后的计划上**（梯度对着对调后的计划算），没有把几种搭配的成绩平均回原计划，那样有偏。
8. **不除组内标准差**，Planner 和 Worker 的 credit 各用整批的一个标准差缩放。
9. **前 8 次更新是热身**：β = 0；Worker 的 λ 和 w 从 1 线性降到设定值（读数还没训练时用 C − V[t]，对任意读数都无偏）。
10. **Worker 个数不奖不罚**：组内基线对所有计划相同，没有按 Worker 数收费或补贴；计划最多 4 行。
11. **两个模型各管各的**：计划的概率和 Planner credit 的更新用 Planner 模型；团队成绩、留一贡献、读数和 Worker credit 的更新用 Worker 模型。训练前的团队就是主表里的 `wideseek` 那一组，所以两组的差别只来自我们的训练。想让一个模型扮演全部角色，用 `--shared --worker-model <模型>`，不给 `--planner-model`。
12. **Planner 不开思考。** WideSeek-R1-4b 的基座是带思考的 Qwen3-4B。开思考的话，计划前面会有一段思考，别的计划的子任务换不进来，换报告就失效了。所以训练和评测都让它直接写计划，`wideseek` 和 `ours` 用同样的方式，才好比较。

## 二、安装和下载

需要 Python 3.10 或以上。

```bash
git clone https://github.com/yo666666yo/caesar-mas-ca.git && cd caesar-mas-ca
pip install -r requirements.txt
python -m unittest discover -s tests -t .          # 73 个单测，十几秒，不下载东西

huggingface-cli login                              # 只有 GAIA 需要，先在它的页面上同意条款
python scripts/download_assets.py --root /data/caesar
source /data/caesar/paths.sh                       # 设好 MODEL、WIDESEEK、BCP、INDEX、GAIA、BC_CSV、CACHE
```

`download_assets.py` 下载全部模型和数据，固定训练题划分，并在本地建好 BM25 索引。断了重跑同一条命令，已完成的会跳过。只训练的话用 `--only base wideseek bcp corpus index`。全部下完约 18 GB，加上索引约 22 GB。

| 内容 | 下载地址 | 大小 | 环境变量 |
|---|---|---|---|
| Worker 的初始权重 Qwen3-4B-Instruct-2507 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 （[ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3-4B-Instruct-2507)） | 8.1 GB | `MODEL` |
| Planner 的初始权重 WideSeek-R1-4b | https://huggingface.co/RLinf/WideSeek-R1-4b | 8.1 GB | `WIDESEEK` |
| 题目 BrowseComp-Plus（830 题，加密） | https://huggingface.co/datasets/Tevatron/browsecomp-plus | 只取题目列，很小 | `BCP` |
| BM25 语料（100,195 篇） | https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus | 1.8 GB | `BCP/corpus` |
| BM25 索引 | 用上面的语料在本地建，见下 | 约 4 GB | `INDEX` |
| GAIA validation | https://huggingface.co/datasets/gaia-benchmark/GAIA （需同意条款；或加 `--gaia-source modelscope`） | 0.1 MB | `GAIA` |
| BrowseComp 原版（加密 CSV） | https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv | 1.2 MB | `BC_CSV` |
| **Ours 的权重** | **还没有**，要先按第四节训练，产物在 `runs/caesar_s1/final_model/planner` 和 `.../worker` | | `OURS` |

- **BM25**：检索用 `bm25s`，不需要 Java 或 Elasticsearch。单独重建：`python -m caesar.tools build --corpus $BCP/corpus --out $INDEX`；试查：`python -m caesar.tools query --index $INDEX "christopher nolan"`。在 1/7 的语料（14,314 篇）上实测建索引 17 秒、内存 2.6 GB，按比例估计全量几分钟、约 18 GB 内存。官方的 [browsecomp-plus-indexes](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes) 是 Lucene 格式，这里用不了。
- **训练题划分**：公开数据只有一个 830 题的 split，所以固定切成 747 训练 / 83 测试，题号在 `data/bcp_split_seed2027.json`。它和实验室服务器上 `browsecomp-plus-echo` 的划分题数相同、题目不同，**不要混用**：BrowseComp 的 300 题是按这份划分排除训练题的，混用时评测会报错退出。
- **访问不了 huggingface.co** 时，先 `export HF_ENDPOINT=https://hf-mirror.com`（这条没有实测）。

**key 只从环境变量读**：`TAVILY_API_KEY`（联网搜索）和 `DEEPSEEK_API_KEY`（判分）。可以自己 `export`，也可以把 key 放进权限 600 的文件，再设 `TAVILY_KEY_FILE` / `DEEPSEEK_KEY_FILE`，脚本会读进环境变量。key 不出现在命令行参数、日志或仓库里；`.env` 已经在 `.gitignore` 里，`.env.example` 只有变量名。训练不需要任何 key。

## 三、冒烟测试（先跑这个）

```bash
source /data/caesar/paths.sh
python -m unittest tests.test_policy_torch tests.test_train_torch -v
bash scripts/smoke.sh 0
```

`smoke.sh` 全程离线、不需要 key，A100 上预计一刻钟以内：2 次更新（每次 2 题 × 4 份计划，中间存一次状态），然后在 4 道 BrowseComp-Plus 测试题上各做一次按计划执行、不拆解对照和按起点读数剪枝的评测。最后打印 `smoke test passed`。**请留意打印出来的 `canonical plans`**：它是格式规范、能参与换报告的计划比例，低于 0.5 时脚本会另外提醒，请把这个数和 `samples.jsonl` 里的几份计划发回来。显存不够时调小 `--set train_tokens=8192` 和 `--set gen_tokens=64000`。

## 四、训练

```bash
source /data/caesar/paths.sh
bash scripts/run_train.sh 0 "1 2 3" &          # 0 号卡，种子 1、2、3 依次跑
```

等价的单条命令：

```bash
python -m caesar.train --planner-model $WIDESEEK --worker-model $MODEL --out runs/caesar_s1 --seed 1 \
    --train-kind bcp --train-data $BCP --search bm25 --index $INDEX --offload
```

- 默认每条曲线 90 次更新，每次 8 题 × 8 份计划，两个模型都是全参训练（不用 LoRA），lr 1e-6。`--offload` 把 fp32 主权重和 AdamW 状态放在 CPU，GPU 上只放两个 bf16 模型（权重约 16 GB，另加激活和 KV cache）。
- **按参数量估算的资源（没有实测）**：CPU 内存每个模型约 48 GB，两个约 97 GB，续跑时读存档还要再多约 48 GB；存档每个模型约 56 GB，写新存档时新旧并存，磁盘请留约 230 GB。不需要续跑就加 `--set save_every=0`。
- 断了重跑同一条命令：每 10 次更新存一次完整状态（两个模型、优化器、β 的历史、分桶校准），从存档续跑。某个模型出现非有限的损失或梯度时只跳过它这一次更新；连续三次更新都有这种情况就停止并写 `stopped.json`。
- 训练用 BrowseComp-Plus 的 747 道训练题和本地 BM25。83 道测试题每 30 次更新用规则判分看一次（`dev.jsonl`），只是监控，不用来挑 checkpoint。
- 消融：`NAME=no_swap EXTRA="--config configs/ablations/no_swap.json" bash scripts/run_train.sh 1 "1 2 3"`，配置见第七节。

每条曲线的输出在 `runs/<name>_s<seed>/`：`config.json`、`log.jsonl`（每次更新的团队成绩、β、分桶校准、换报告接受率、报告的核查结果、读数和实际贡献的相关、token 和耗时）、`dev.jsonl`、`samples.jsonl`（每 5 次更新存一条完整轨迹，含每一步的读数和 credit）、`final_model/planner` 和 `final_model/worker`。

## 五、评测（主实验三组）

主实验比较三个系统：

| 系统 | Planner | Worker |
|---|---|---|
| `qwen3` | 基座 Qwen3-4B（`$MODEL`） | 基座 Qwen3-4B（`$MODEL`） |
| `wideseek` | WideSeek-R1-4b（`$WIDESEEK`） | 基座 Qwen3-4B（`$MODEL`） |
| `ours` | WideSeek-R1-4b 经我们的 Planner credit 训练后（`$OURS/planner`） | Qwen3-4B 经我们的 Worker credit 训练后（`$OURS/worker`） |

每个系统的 Aggregator 和它的 Worker 用同一个模型。`ours` 就是 `wideseek` 这一组再经过我们的训练，所以这两行的差别来自训练；训练里 credit 规则本身的作用，要看用同样初始模型、同样数据的消融（第七节的 `shared_reward`）。

要分清两种角色各贡献多少，再跑 `SYSTEMS="ours_planner ours_worker" bash scripts/run_eval.sh 0`，对应论文的角色互换表：`ours_planner` 是训练后的 Planner 配基座 Worker，`ours_worker` 是原版 WideSeek Planner 配训练后的 Worker。

```bash
source /data/caesar/paths.sh
export OURS=$PWD/runs/caesar_s1/final_model
export TAVILY_KEY_FILE=... DEEPSEEK_KEY_FILE=...        # 或者直接 export 两个 key

# BrowseComp 的 300 题已经固定在 data/browsecomp_eval300_seed2027.json 里，不用再抽

bash scripts/run_eval.sh 0        # 3 个系统 × 2 个基准 ×（按计划执行 + 不拆解对照），最后打印主表
```

单条命令的写法见 `python -m caesar.evaluate -h`。几点说明：

- **GAIA**：validation 里没有附件的 127 题（Level 1/2/3 为 42/66/19），Tavily 联网搜索，分 Level 报告。主指标是 DeepSeek 判分，同时保留 GAIA 官方的 quasi-exact match（`greedy_accuracy_rule`）。
- **BrowseComp**：原版 1,266 题里随机取 300 题，种子 2027。BrowseComp-Plus 的 830 题全部来自 BrowseComp，所以先去掉 747 道训练题，再从剩下的 519 题里抽，去掉了多少题记在 JSON 的 `excluded_as_training_overlap` 里。抽取用 `sha256("<seed>:<行号>")` 排序，不依赖 Python 版本。JSON 里只有种子和官方 CSV 的行号，没有解密后的题目。判分用 BrowseComp 官方的 grader 模板，模型是 DeepSeek（默认 `deepseek-v4-pro`，`--judge-model` 可改）。
- **WideSeek-R1-4b 不开思考**：三组 Planner 用同一段 prompt，都直接写计划，生成上限都是 192 token，和训练时一致。审稿人可能会问原版 WideSeek 开思考会不会更好，想补这一行就跑 `SYSTEMS=wideseek_think MODES=decompose bash scripts/run_eval.sh 0`（思考加计划最多 1024 token）。
- **不拆解对照**（`--mode control`）：Planner 照常写计划，只取它的行数 n，然后派 n 个 Worker 各自直接搜原题，步数上限相同。它只用于评估时的附加分析（论文附录），训练时的 Planner credit 不用它：credit 衡量的是一份计划相对于同一道题其他采样计划的表现。
- **推理时剪枝**：`--planner-model $OURS/planner --worker-model $OURS/worker --prune-threshold <阈值>`，起点读数低于阈值的子任务不执行（每份计划至少留读数最高的一行）。读数是训练出来的，所以 Worker 模型要用我们的 checkpoint。`result.json` 的 `greedy_cost` 里有每题实际执行的 Worker 数、工具调用数和生成 token 数。
- 搜索结果按请求内容缓存在 `$CACHE`，所有系统共用一个目录，同一个 query 看到的网页就是同一份，重跑不会再发请求。
- 解码是 greedy；`--samples 4` 另加 4 次采样（avg@4、pass@4）。

每次评测输出 `result.json`、`per_question.json` 和完整轨迹 `<bench>_greedy.jsonl`。`python scripts/collect_results.py results` 重新打印主表。

## 六、超参（论文引用这一节）

默认值在 `caesar/config.py`，`configs/default.json` 是同一份（单测保证两边一致）。

| 含义 | 配置项 | 值 |
|---|---|---|
| 每题计划份数 G | `plans_per_question` | 8 |
| 每次更新的题数 P | `questions_per_update` | 8 |
| 计划最多行数 K_max | `max_lines` | 4 |
| Worker 工具调用上限（之后必须交报告） | `worker_tool_calls` | 4（即最多 5 步） |
| 每次搜索返回条数 / 每条显示词数 / 打开页面显示词数 | `search_topk` / `passage_words` / `open_words` | 3 / 120 / 400 |
| 生成上限（Planner / Worker 每步 / Aggregator） | `max_new_*` | 192 / 320 / 64 token |
| 采样温度、top-k（训练 rollout） | `temperature`、`top_k` | 1.0、20 |
| GAE λ，折扣 γ | `gae_lambda`、`gamma` | 0.95、1.0 |
| 「实际贡献 − 交卷后读数」的权重 w | `terminal_weight` | 0.2 |
| 编造原文记的贡献 | `c_min` | −1 |
| PPO 裁剪 ε，每批的优化步数 | `clip_eps`、`ppo_epochs` | 0.2、2 |
| 读数回归的损失权重 | `value_coef` | 0.5 |
| 读数用的两个保留 token | `readout_plus`、`readout_minus` | `<\|box_start\|>`、`<\|box_end\|>` |
| β 的热身 / 回归窗口 / 上限 | `beta_warmup`、`beta_window`、`beta_max` | 8 次更新 / 16 次更新 / 1 |
| 分桶数（按起点读数的分位数） | `n_buckets` | 4 |
| 判定漂移的门槛 | `drift_z`、`drift_min_count` | 均值超过 3 个标准误，且桶内至少 48 条子任务 |
| 漂移时 β 的缩小系数 | `beta_shrink` | 0.5 |
| 每题换报告的采样步数 M | `n_swaps` | 32 |
| λ、w 的热身 | `warmup_updates` | 8 次更新 |
| 更新次数、学习率、梯度裁剪 | `updates`、`lr`、`max_grad_norm` | 90、1e-6、1.0 |
| 初始模型 | `--planner-model`、`--worker-model` | Planner：WideSeek-R1-4b；Worker 和 Aggregator 共用：Qwen3-4B-Instruct-2507。两个都训练全部参数 |
| 训练数据 | — | BrowseComp-Plus 训练集 747 题，本地 BM25（语料 100,195 篇） |
| GAIA 子集 | — | validation 无附件题，127 题，联网搜索 |
| BrowseComp 子集 | `--n`、`--subset-seed` | 300 题，种子 2027，先排除训练题 |
| 判分 | — | DeepSeek（`deepseek-v4-pro`），BrowseComp 官方 grader 模板 |
| 搜索 | — | Tavily `search`（basic）和 `extract` |

这些值是按已有 baseline 的设置和 PPO 的常用值定的，没有调过。要改用 `--set key=value` 或 `--config`。

## 七、消融开关

`configs/ablations/` 下每个文件对应一行消融，文件里的 `_comment` 写了含义。所有消融都从同样的两个初始模型出发：

| 文件 | 改了什么 |
|---|---|
| `shared_reward.json` | Planner 和 Worker 的每一步都拿同一个团队分（MATPO、WideSeek-R1 的做法） |
| `report_level.json` | Planner 拿团队分；Worker 每份报告一个留一贡献，各步共用（SHARP 的粒度） |
| `no_reading_correction.json` | Planner 不扣读数差（β = 0），保留换报告 |
| `no_swap.json` | 不换报告，保留读数差 |
| `uniform_swap_weights.json` | 换报告时不按联合概率加权 |
| `no_reread.json` | 对调后不重读读数，沿用原计划下的读数 |
| `no_bucket_calibration.json` | 不做分桶校准 |
| `worker_report_level.json` | Planner 用完整方法，Worker 只到报告级 |
| `terminal_weight_1.json` | w = 1，队友的运气全部进入 Worker 的 credit |
| `lambda_1.json` | λ = 1、w = 1，Worker credit 退化为 C − V[t] |

## 八、开销

每次更新的搜索执行数和普通 GRPO 相同（P × G 份计划各执行一次）。credit 只多前向，不生成、不重跑搜索、不调判分模型：

- 团队成绩：每份计划 1 次 Aggregator 前向；留一贡献：每份通过核查的报告 1 次。
- 读数：每个 Worker 每步 1 次，交卷后 1 次。
- 换报告：每题 M 步，每步算 2 份新计划的概率（很短），被接受后给 2 份新计划打分（Aggregator 前向各 1 次）并重读它们各行的起点和交卷读数（短上下文）。见过的计划有缓存。

`log.jsonl` 里的 `aggregator_passes`、`pairing_rereads`、`sec_credit` 记录实际数量和耗时。还没有实测，跑完冒烟测试后请把 `sec_generate`、`sec_credit`、`sec_update` 发回来。

## 九、交回什么

每条曲线的 `config.json`、`log.jsonl`、`dev.jsonl`、`samples.jsonl`，每次评测的 `result.json`、`per_question.json` 和轨迹 jsonl，不要权重。失败或中途停止的种子也保留并注明。

## 十、目录

```text
caesar/
  planner_ca.py   Planner credit：读数差校正、β、分桶校准、兄弟计划换报告（纯 Python）
  worker_ca.py    Worker credit：读数变化上的 GAE、读数的回归目标（纯 Python）
  credit.py       从执行完的 rollout 到训练样本：团队成绩、留一贡献、读数、两种 credit
  team.py         Planner → Workers → Aggregator 的编排和轨迹记录
  evidence.py     报告引文的逐字核查
  prompts.py      三个角色的 prompt 和读数后缀
  policy.py       模型：生成、前向打分、读数、PPO 裁剪更新（torch）
  train.py        训练入口        evaluate.py  评测入口
  tools.py        Tavily 搜索 / 本地 BM25      data.py  数据集      judge.py  判分
  config.py       全部超参
configs/          default.json 和消融配置
scripts/          download_assets.py、smoke.sh、run_train.sh、run_eval.sh、prepare_browsecomp.py、collect_results.py
tests/            CPU 单测（73 个，其中 14 个需要 torch）
```
