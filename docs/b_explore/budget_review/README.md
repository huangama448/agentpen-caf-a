# B 补验 · 哪些新闻值得追加推理？

在相同标题名额下，美股的分歧探针比低置信度策略多覆盖了 18 条改答，A 股只多 1 条。美股每捕获一次改答的估计生成量较低，但两市场的探针策略都用了更多总 token。**这项实验检验能否找到模型会改答的新闻，没有检验改答能否提高股价方向准确率。**

## 5% 预算下的主比较

以每个市场所有实际改答为分母。分歧探针按第 27 层逻辑回归预测的高分歧概率排序，低置信度按 `1 − max(P0)` 排序。表中每格依次给出命中条数和覆盖率。最后两列均为百分点。

| 评估集 | 有效标题 | 名额 | 全部改答 | 分歧探针 | 低置信度 | 覆盖率差 | 配对 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 美股 · A 重训探针，旧集 | 2,282 | 115 | 531 | 93 · 17.51% | 75 · 14.12% | +3.39 | [1.38, 6.08] |
| A 股 · A 重训探针，旧集 | 2,298 | 115 | 301 | 69 · 22.92% | 68 · 22.59% | +0.33 | [−3.89, 4.87] |
| 美股 · 原 v2 探针，扩展集 | 7,934 | 397 | 1,789 | 289 · 16.15% | 228 · 12.74% | +3.41 | [2.03, 4.97] |
| A 股 · 原 v2 探针，扩展集 | 7,993 | 400 | 1,028 | 252 · 24.51% | 233 · 22.67% | +1.85 | [−0.68, 4.17] |

[逐项差值和区间](paired_5pct.csv)采用 2,000 次标题级配对自助抽样，种子 2026。两种策略使用同一组有放回样本，分别重新选满前 k 个位置，再计算改答覆盖率之差。取 2.5% 和 97.5% 分位数。区间未校正多重比较，也未按公司或交易日聚类。两套美股结果方向相同，A 股的两个区间均跨零。

[仅保留原验证划分](validation_5pct.csv)后，美股旧集命中 12 对 5，A 股为 6 对 8。扩展集对应 64 对 59 和 54 对 61。A 股的优势在这两个切片上都反向。切片重新取整并排名，不能与整集合并计数。

## 如何读表

- [预算表](budget.csv)共 180 行。重训部分有 2 个市场、2 种排序目标、6 种策略、6 档预算，共 144 行。另有 36 行 `score_family=v2` 复核原探针。两组交换了训练池和评估池，不能合并，也不能当作两次独立的时间外测试。
- 每个旧集有 2,300 条。两种目标都排除 D 缺失的美股 18 条和 A 股 2 条。扩展集同样从各 8,000 条中排除 66 条和 7 条。D 为两种回答分布的分歧，按 A 固定的市场阈值与 1e−6 容差二值化。改答 `flip` 指 P 与 Q 的最大概率方向不同，类别顺序为涨、跌、不确定。P 和 Q 来自多次采样。
- 排序目标 `D` 和 `flip` 都比较表层文本特征、GTE、L27 LR、L27 MLP、低置信度和随机选择。GTE 与 MLP 使用 A 导出的三种子平均概率。各市场在同一有效池内按 1%、2%、5%、10%、20%、50% 向上取整，按分数降序、同分按 hid 升序。随机组给出无放回抽样的精确期望，允许小数命中，未生成虚构名单。
- `precision_flip` 用入选数作分母，`recall_flip` 用全部改答数作分母。`agree_with_Q` 为假设入选标题采用 Q、其余采用 P 时与全 Q 方向相同的占比。`hits_highD` 和 `recall_highD` 衡量高分歧覆盖。历史部署按原划分单独取名额，并使用 P0 与单次 Q1。此处的模拟名单不能替代当时的真实输出。
- 描述性结果中，直接预测改答的 L27 MLP 在 5% 名额下命中美股 110 条、A 股 94 条。保留任务书指定的 D 逻辑回归作为主比较，避免用同一批结果重新选主方法。

![美股两种排序目标下的改答覆盖率](US_budget.png)
![A 股两种排序目标下的改答覆盖率](CN_budget.png)

## 生成量估算与历史实测

[估计成本](estimated_cost.csv)使用 B v2 子集上每条标题 5 次思考的平均生成长度作为单次估计。先按分数选标题，再按名单加总。成本表只覆盖旧集 144 行。随机策略的单位成本为期望生成量除以期望命中数。零命中时留空。

| 市场 | 每种策略名额 | 分歧探针估计 token | 低置信度估计 token | 每次改答 token，探针 / 低置信度 |
|---|---:|---:|---:|---:|
| 美股 | 115 | 65,061 | 58,134.4 | 699.6 / 775.1 |
| A 股 | 115 | 57,975 | 53,272.6 | 840.2 / 783.4 |

[零追加和全追加](endpoints.csv)分别提供下限与上限。等名额不保证等 token，曲线上的各点沿用相同名额策略，未根据真实生成长度挑选标题。

![美股生成量与覆盖率](US_cost.png)
![A 股生成量与覆盖率](CN_cost.png)

[历史调用核对](actual_call_totals.csv)对每个市场 v2 包内的三份 `think_budget` 日志求和，与 B 的[历史成本表](../../b15/llm_cost.csv)逐项比对。最终入选量取各批一致的 `n_selected`，成功量取最终接口表 `called=1`。重算产生的追加调用包含在累计量里，不能当作不同标题。

| 市场 | 总标题 | 累计调用 | 最终入选 | 成功解析 | 入选后回退 | 累计生成 token | 累计秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 美股 | 670,123 | 34,724 | 33,507 | 25,280 | 8,227 | 20,447,764 | 2,762.87 |
| A 股 | 1,340,717 | 67,332 | 67,038 | 61,665 | 5,373 | 32,564,530 | 3,473.82 |

相对每条标题追加一次推理，累计调用量分别少 94.82% 和 94.98%。[历史交接说明](../../b_handoff.md)报告入选后的截断率约为 24.2% 和 7.9%，不能从发布表逐条辨认截断。未测同硬件的端到端节时，不能据此宣称整体训练成本降低 95%。暂未在项目公开说明中找到 U2 的正式验收定义，成本分析单列。

## 交付与复跑

**给 C**　使用 `bc_results/b_calls_v1/US_calls.csv.gz` 和 `CN_calls.csv.gz`。表含 `market, hid, called, source_version`，版本为 `b-complexity-v2`。`called=0` 包括未入选和解析失败两类，`selected` 只对已知成功者填 1，`truncated` 与 `token_count` 留空。将美股文件原样放入 C 的 `bc_inputs/`。不要把 `simulated_selections.csv.gz` 接入股票实验。

**给 A**　`b_u1_v1` 含名额对照、复核、区间和验证切片，`b_cost_v1` 含估计量、端点和实测累计数。每个运行目录有 `run.json`。完整交付包另含执行记录、逐条名单、依赖版本、代码提交号和校验清单。这里的执行记录仅覆盖本次 CPU 离线重算，未重训 Qwen、探针或 CAF。

在新目录运行，需 Git 与 Python 3.11 或 3.12。本次测试使用 3.12.3。PyArrow 19.0.0 在本机读取冻结 Parquet 时报错 `Repetition level histogram size mismatch`，现固定为验证通过的 16.1.0。

```bash
git clone --branch b/budget-evidence-v1 https://github.com/huangama448/agentpen-caf-a.git caf-budget
cd caf-budget
git fetch origin tag a-report-sections-v1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_B_budget.txt
python -m pytest -q tests/test_budget_review.py
python scripts/b_explore/budget_review.py check
python scripts/b_explore/budget_review.py calls b_calls_v1
python scripts/b_explore/budget_review.py budget b_u1_v1
python scripts/b_explore/budget_review.py cost b_cost_v1
python scripts/b_explore/verify_budget_delivery.py
```

`check` 和 `budget` 只读 Git 对象。`calls` 和 `cost` 会将 v2 分片下载到 `bc_inputs/`，也可提前放入校验一致的两份合并 ZIP。相同的输出目录会拒绝覆盖。验收脚本按上面的三个目录名读取，并用另一种排序实现核对 68,380 条模拟入选记录，逐行对比 2,010,840 条真实调用状态。

## 来源与局限

- [A 固定提交](https://github.com/huangama448/agentpen-caf-a/tree/3675d1d95a12df9dcf867b5eb83c362e12ea063b/results/probe_ext)提供 16 份分数与标签，逐文件核对 SHA-256。[B v2 发布包](https://github.com/huangama448/agentpen-caf-a/releases/tag/b-complexity-v2)提供调用、采样标签和成本日志。代码基于 [B 原分支](https://github.com/huangama448/agentpen-caf-a/commit/f54102077ed572036d00618d9bd8b0ee7c164877)，计算提交为 `c4285ef33ca39877d497c776fc9f44faae6afc64`。
- 所有旧集有效标签均用 B 的 D、P、Q 独立复算，低置信度和扩展集原探针分数也已与 v2 对齐。新旧标题 ID 不重复，但日期范围重叠。旧集曾用于模型开发。[A 的 S5 随机标签控制](https://github.com/huangama448/agentpen-caf-a/blob/3675d1d95a12df9dcf867b5eb83c362e12ea063b/results/probe_ext/ablation_status.md)未通过，12 项中有 4 项触发警报。结果用于探索性分析，无法排除所有泄漏风险。
- 上游新闻数据来自 [CMIN](https://github.com/BigRoddy/CMIN-Dataset)，见[仓库保存的许可文本](../../CMIN_LICENSE.txt)。本次只分发统计、派生 ID 与调用标记、名单和运行证据，不包含原文、模型权重或原始分片。
