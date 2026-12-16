# 成员 B：大模型与复杂度 —— 代码与操作手册

[查看 B 的等名额补验、成本表和 C 调用表说明](docs/b_explore/budget_review/README.md) · 冻结分数可在 CPU 上复跑。

对应《研究方案_作业版》第 7 节、10.1（B4）、10.4 诊断 5、10.6、10.7、13.4。
目录结构与 12.1 节一致，A 建好团队仓库后，把本文件夹里的 `llm/ complexity/ models/baseline_b4.py eval/{memory_test,diag_restate,llm_cost}.py tests/ scripts/` 原样拷进去。

## 0. 环境（B-1）

在有 NVIDIA 显卡的 Linux 服务器上（vLLM 不支持 Mac）：

```bash
conda create -n caf python=3.11 -y && conda activate caf
pip install -r requirements_B.txt
huggingface-cli download Qwen/Qwen3-4B
huggingface-cli download microsoft/deberta-large-mnli   # 英文语义聚类用
pytest -q tests/                                         # 9 个单元测试应全部通过
```

AutoDL 实例（重庆A区 749机）上模型已下好，用本地路径：

```bash
export CAF_LLM=/root/autodl-tmp/models/Qwen3-4B
export CAF_NLI=/root/autodl-tmp/models/deberta-large-mnli
```

B-2 提示词示例：`python llm/show_prompts.py` → `docs/prompt_examples.md`（只要分词器，无卡可跑）。

换模型（如 Qwen3-8B）：`export CAF_LLM=Qwen/Qwen3-8B`，**全组统一**。

## 1. 按天操作

| 天 | 编号 | 命令 | 看什么 |
|---|---|---|---|
| 1 | B-1 B-2 | 装环境；提示词已写好在 `llm/prompts.py`（附录 A 全部 + 中文译本 + 中文裁判） | 两种思考模式各生成一条示例 |
| 2 | B-3 | `python llm/tokenizer_check.py` | `logs/tokenizer_check.txt` 结论为"通过" |
| 2 | B-4 | `bash scripts/speed_test.sh "US CN"` | 需要 A 的 `headlines.parquet`，每个市场测 100 条 |
| 3 上午 | B-5 | 上一步自动生成 `docs/checkpoint1.md` | 拿它去开检查点 1，定降级级别 |
| 3–5 | B-6 | `python llm/score_relevance.py --market US`（再跑 CN） | 解析成功率 > 98%；**第 5 天交 relevance 给 A** |
| 4–5 | B-7 | `python llm/forward_hidden.py --market US` | P0 行和 = 1；**第 5 天交 p0 给 A** |
| 5 | B-8 | `pytest tests/`；`python complexity/semantic_entropy.py --handcrafted tests/se_handcrafted.json` | 20 个手工例子（中英各 10）判断正确率 |
| 5–7 | B-9 | `python llm/sample_subset.py --market US` | 截断比例 |
| 7 | B-10 | `python complexity/semantic_entropy.py --market US` | 人工填 `docs/se_quality_check_US.md`，合理率 ≥ 70%；D 不能几乎全为 0 |
| 8 | B-11 | `python complexity/probe.py --market US` | `results/probe_auroc_US.csv`、散点图 |
| 8–9 | B-12 | `python llm/think_budget.py --market US --rho 0.05` | 1 级降级时跳过 |
| 9 | B-13 | `python complexity/merge.py --market US` | 内置字段检查，通过后把打印的交接消息发群里 |
| 10 | B-15 | `python models/baseline_b4.py --market US`；`python eval/memory_test.py --market US` | |
| 10–11 | B-16 | `python eval/diag_restate.py --market US` | 人工填 `docs/restate_check_US.csv`，再运行一次得出正则准确率；拿到 C 的注意力后加 `--attn B2=… --attn CAF=…` |
| 11 | B-17 | `python eval/llm_cost.py` | `results/llm_cost.md`：成本表 + 按需思考节省比例 |

一键：`bash scripts/run_B.sh US`（第 3–9 天的全部步骤），`bash scripts/run_B_after.sh US`（第 10–11 天）。
**所有脚本都能断点续跑**：中断后重新执行同一条命令，已完成的条目会跳过（原始输出存在 jsonl 里）。
大任务用 `nohup … > logs/xxx.log 2>&1 &` 后台跑。

## 2. 输出文件

```
artifacts/{M}/llm/main/
  relevance_raw.jsonl  relevance.parquet          7.2
  hidden_L{l}.npy  hidden_index.parquet  p0.parquet  7.3
  subset.parquet  sample_nothink.jsonl  sample_think.jsonl  entail_cache_*.jsonl  labels.parquet  7.4
  probe.parquet                                   7.5
  think_budget_raw.jsonl  think_budget.parquet    7.6
artifacts/{M}/complexity.parquet                  7.7 接口文件 → 交给 C
artifacts/{M}/complexity_rho0.parquet             消融 A7（ρ=0）用
logs/cost/main/*.json                             每一步的 token、耗时、显存 → llm_cost.py 汇总
```

（方案 7.x 节写的中间文件路径是 `complexity/{M}_*.parquet`，跟代码目录同名，这里改放到 `artifacts/{M}/llm/main/`；接口文件位置不变。交给 A 的两份早期文件仍按 docs/interfaces.md 写到 `complexity/{M}_relevance.parquet`、`complexity/{M}_p0.parquet`：只在 `--tag main` 且不带 `--limit` 的全量运行时写，测速不会覆盖。relevance 存为 0–10 整数，两次解析失败记 0、parse_ok=0。）

## 3. 交给 C 的约定（写进 docs/interfaces.md）

- `c_k = [s_hat_P, s_hat_Q, d_hat, relevance/10]`
- `called=0` 的标题，`q1_*` 已直接填成 `p0_*`，所以 **δ_k 统一取 `q1_*` 即可**。
- `source="true"`：这条标题在采样子集里，有真实复杂度（3 级降级时用）。`s_hat_*` 和 `d_hat` 一律是探针输出，子集训练标题用的是折外预测。
- `called=1` 只给思考后方向成功解析的标题；被截断、解不出方向的标题退回 P0。

## 4. 需要 A 配合

- `headlines.parquet` 用 A 的 **company v2 数据包**（接口 v1.1，多一列 `company`：美股取 raw csv 的 `name`，A 股为股票简称）。提示词里的公司名用 `company`，股票标识用 `ticker`。旧版 v1 没有这一列时代码退回 ticker；B 还没用旧版生成过任何输出，所以只有一个提示词版本。
- 划分 `split` 按标题日期划；`samples.parquet` 的 `hids` 和 `mask` 存成长度 10 的列表。

## 5. 和方案的细微差异（报告/decisions.md 里写明）

| 位置 | 方案 | 代码 | 理由 |
|---|---|---|---|
| 7.2 打分 max_tokens | 不思考统一 64 | 128 | "受影响股票"列表常超 64，截断会导致 JSON 解析失败 |
| 7.2 解析失败重试 | 重试 1 次 | 重试时用不思考采样参数（T=0.7） | 贪心重跑结果不变，重试没有意义 |
| 7.3 首词候选 | 涨/跌/不确定 | 每类同时算"带/不带前导空格"两种写法，概率相加 | 不同写法分到不同 token，只算一种会漏掉概率 |
| 7.4 聚类 | — | 理由完全相同 → 直接同簇（省裁判调用）；理由为空的答案无法判断蕴含，同方向的空理由单独成一个"缺理由"簇，不与有理由的答案合并，并在 labels.parquet 记录 n_noreason_P/Q | 按 C 的审查修改（原规则"有一方为空就同簇"会让结果依赖答案顺序） |
| 7.4 英文等价判断 | 双向蕴含 | DeBERTa-MNLI 三分类，非严格判据：两个方向都不是"矛盾"且不全是"中性"（Farquhar 等 2024 公开代码默认） | 严格双向蕴含把只差一个细节的同义理由拆开，US 人工质检合理率 15% < 70%，按方案调整判据后重算（v2，docs/se_quality_check_US_v1.md 为旧结果） |
| 7.4 D 缺失 | — | 某一模式（通常是思考）没有任何有效答案时 D 记为 NaN，探针训练剔除该行；SE_Q 为 NaN 的行同样剔除 | 平滑后的均匀分布会让 D 虚高（约 0.28，中位数仅 0.008） |
| 10.7 记忆检验 | 对 50% 做二项检验 | 另对"总猜多数类"的准确率再做一次 | 测试期涨跌不平衡时，只和 50% 比会把类别偏差误当成记忆 |

## 6. 没有显卡时怎么验证代码

```bash
python tests/make_fake_data.py                                    # 造 FAKE_US / FAKE_CN
EXTRA="--n-train 200 --n-val 50" bash scripts/run_B.sh FAKE_US dummy
bash scripts/run_B_after.sh FAKE_US dummy
```
dummy 后端不加载模型，会输出格式正确的随机结果，所以这里的 AUROC 约 0.5 是正常的。用完删掉 `artifacts/FAKE_*`、`results/`、`logs/`。
