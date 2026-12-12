# B 交接：相关分、P0、真实复杂度（B-6 至 B-13）

日期：2026-12-12（v2）。代码在 `b/llm-complexity` 分支；数据文件在 GitHub Release **`b-complexity-v2`** 的附件里（不进 Git，按 .gitignore 约定）。

> **v2 替换 v1**：US 人工质检未通过（合理率 15%），按方案调整英文聚类判据后重算；同时修复 D 缺失处理。`relevance` 和 `p0` 与 v1 完全相同；`complexity.parquet`、`complexity_rho0.parquet`、`labels.parquet` 两个市场都要换成 v2（CN 只有 D 探针重训带来的小变化）。详见第 4 节。

## 1. 文件清单

每个市场一个包：`B_handoff_US.zip`、`B_handoff_CN.zip`。在项目根目录解压：

```bash
python -m zipfile -e B_handoff_US.zip .
python -m zipfile -e B_handoff_CN.zip .
```

| 文件 | US 行数 | CN 行数 | 给谁 | 用途 |
|---|---:|---:|---|---|
| `complexity/{M}_relevance.parquet` | 670,123 | 1,340,717 | A | 生成正式样本（相关分 ≥ 5 的标题） |
| `complexity/{M}_p0.parquet` | 670,123 | 1,340,717 | A | B3 基线 |
| `artifacts/{M}/complexity.parquet` | 670,123 | 1,340,717 | C | CAF 主实验（ρ = 5%） |
| `artifacts/{M}/complexity_rho0.parquet` | 670,123 | 1,340,717 | C | 消融 A7（ρ = 0，不思考） |
| `artifacts/{M}/llm/main/labels.parquet` | 2,300 | 2,300 | 报告 | 采样子集的真实 SE_P、SE_Q、D |
| `results/probe_auroc_{M}.csv`、`results/probe_scatter_{M}.png` | | | 报告 | 每层探针 AUROC、散点图 |
| `docs/se_quality_check_{M}.md` | | | 报告 | 检查点 2 人工质检表（已填写） |
| `logs/cost/main/{M}_*.json` | | | B-17 | 每一步的调用数、token、耗时 |

每个包里有 `B_handoff_{M}_manifest.json`（每个文件的行数、字节数、SHA256）；Release 另附总清单 `B_handoff_manifest.json`。
四份 complexity 表都已用 C 的 `scripts/check_interface.py --phase complexity` 在服务器上检查通过（标题数、13 列、dtype、P0/Q1 行和、called=1 独热、called=0 时 Q1=P0、ρ=0 时 called 全 0）。

## 2. 主要结果

| 项目 | US | CN | 方案要求 |
|---|---:|---:|---|
| 相关分解析成功率 | 100.00% | 100.00% | > 98% |
| 相关分 ≥ 5 的比例 | 63.7% | 82.8% | |
| P0 均值（涨 / 跌 / 不确定） | 0.389 / 0.489 / 0.122 | 0.663 / 0.246 / 0.091 | 每行和为 1 ✔ |
| 采样子集（训练 + 验证；股票数） | 2,000 + 300；106 | 2,000 + 300；295 | |
| 人工质检合理率（20 条，含"基本合理"） | 75%（v1：15%） | 90% | ≥ 70% ✔ |
| D > 0.01 的比例 | 40.3% | 28.5% | 不能几乎全为 0 ✔ |
| D 为 NaN（某一模式无有效答案，探针剔除） | 18 | 2 | |
| 子集思考截断率（768 token） | 8.7% | 2.9% | 记录 |
| 探针验证 AUROC：SE_P | 0.693（L27） | **0.587**（L27） | H3：≥ 0.70；< 0.6 见第 14 节 |
| 探针验证 AUROC：SE_Q | 0.635（L34） | 0.708（L34） | |
| 探针验证 AUROC：D | 0.921（L27） | 0.882（L27） | |
| 按需思考：选中 / 成功解析 | 33,507 / 25,280 | 67,038 / 61,665 | ρ = 5% |
| 按需思考截断率 | **24.2%** | 7.9% | 记录 |
| called = 1 的比例 | 3.77% | 4.60% | |

说明：
- 按需思考被 768 token 截断、解析不出方向的标题记为 called = 0（Q1 = P0）。US 截断率明显偏高，报告里要写出来；max_tokens 768 是方案规定的值，没有改。
- 探针的 C 在三个候选里都选到 0.01（正则化最强）。

## 3. 对 C 审查（docs/review_B_by_C.md，基于 e8b24ec）的处理

三条都已修复并重跑受影响的步骤（标签 → 探针 → 按需思考 → 合并），修复前的结果备份在服务器 `artifacts/{M}/llm/main/v1_before_review/`。

| 条目 | 修改 | 对结果的影响 |
|---|---|---|
| 1 [高] 二值化比较符不一致 | `make_rule` 只在训练子集上定阈值和比较符，验证集与全部标题沿用同一规则；验证集单类时 AUROC 记 NaN | 本次数据训练集都是两类，规则一直是 `>`，验证 AUROC 不变 |
| 2 [中] 折外预测未嵌套选 C | 外层 5 折折外预测，每个外层训练折内各自 GridSearchCV 选 C；最终探针在全部训练子集上选 C，只用于子集外标题 | 训练子集折外 AUROC 小幅变化（如 US D 0.897 → 0.896）；验证 AUROC 不变；按需思考只新增 US 16 条、CN 30 条调用 |
| 3 [中] 空理由吸收其他答案 | 同方向的空理由答案单独成一个"缺理由"簇，不与有理由的答案合并；labels.parquet 新增 `n_noreason_P/Q` | 空理由很少：US 思考 20/10,486，CN 9/11,162，不思考均为 0 |

新增测试 `tests/test_probe.py`，并在 `tests/test_semantic_entropy.py` 加入 C 的两个复现例子；B 的测试 13 项全部通过。

`merge.check` 的检查范围较窄这一点没有改：交付前统一用 C 的 `check_interface.py` 验收（见第 1 节）。

## 4. v2：人工质检与重算（检查点 2）

人工质检（B-10，每个市场 20 条）由 B 完成，判定口径：合理＝聚类无误；基本合理＝每种模式最多多拆出 1 簇（计入通过）；不合理＝任一模式中同一理由多拆出 2 簇及以上。

| | 合理 | 基本合理 | 不合理 | 合理率 |
|---|---:|---:|---:|---:|
| US v1（严格双向蕴含） | 0 | 3 | 17 | 15% ✗ |
| US v2（非严格判据） | 7 | 8 | 5 | 75% ✔ |
| CN（Qwen 裁判，未改） | 8 | 10 | 2 | 90% ✔ |

- **原因**：DeBERTa-MNLI 的严格双向蕴含会把只多一个细节的同义理由（如 "AMZN's stock" 和 "the stock"）判为"中性"并拆开，US 的 SE 主要反映措辞差异。
- **修改**：英文改用 Farquhar 等（2024）公开代码的默认非严格判据——两个方向都不是"矛盾"、且不是两个方向都"中性"就算同义（NLI 三分类结果缓存在 `entail_cache_en3.jsonl`）。中文不变。
- **D 缺失**：某一模式（几乎都是思考）5 条答案全部没解析出方向时，平滑后的均匀分布会让 D 虚高（约 0.28，中位数 0.008）。v2 起这类行 D 记为 NaN，探针训练时剔除（SE_Q 为 NaN 的行同理）。
- **重算**：两个市场都重跑 标签 → 探针 → 按需思考 → 合并；四份 complexity 表再次通过 C 的 `check_interface.py`。v1 结果备份在服务器 `artifacts/{M}/llm/main/v1_strict/`，v1 质检表见 `docs/se_quality_check_{M}_v1.md`。
- **残留问题**：非严格判据下仍有轻度过分拆分，集中在思考模式，报告里如实说明。

## 5. 接下来按方案谁做什么

- **A**：用 `{M}_relevance.parquet` 生成正式 `samples`、`samples_b3`、`samples_b5`（B3 用 `{M}_p0.parquet`），用 `check_interface.py` 验收后交给 B、C，附行数、提交号和 SHA256；继续 A-10 骨干调参（检查点 2：验证 ACC 53%–57%、MCC > 0.03）和 C 的代码审查。
- **C**：把 v1 的 complexity 表换成 v2，用 `check_interface.py` 验收；拿到 A 的正式样本后做 C-7（随机复杂度下跑通 CAF，与 B2 相当），再按方案跑主实验、消融（A7 用 `complexity_rho0.parquet`）和显著性检验。
- **B**：人工质检已完成（见第 4 节）；拿到 A 的正式样本后跑 B-15 基线 B4 和记忆检验（`scripts/run_B_after.sh`，记忆检验需要 GPU），再做 B-16 诊断 5、B-17 成本统计。
- **三人在检查点 2 决定**：CN 的 SE_P 探针验证 AUROC 0.587 < 0.6。按第 14 节风险表，复杂度模块只在有真实复杂度的子集股票上做实验，写成探索性结果。另外 H3 的验收线是 0.70，目前两个市场的 D 和 CN 的 SE_Q 达到，US 的 SE_P（0.693）接近。
