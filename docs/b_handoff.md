# B 交接：相关分、P0、真实复杂度（B-6 至 B-13）

日期：2026-12-12。代码在 `b/llm-complexity` 分支；数据文件在 GitHub Release `b-complexity-v1` 的附件里（不进 Git，按 .gitignore 约定）。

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
| `docs/se_quality_check_{M}.md` | | | B 填写 | 检查点 2 人工质检表 |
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
| D > 0.01 的比例 | 41.1% | 28.6% | 不能几乎全为 0 ✔ |
| 子集思考截断率（768 token） | 8.7% | 2.9% | 记录 |
| 探针验证 AUROC：SE_P | 0.644（L18） | **0.587**（L27） | H3：≥ 0.70；< 0.6 见第 14 节 |
| 探针验证 AUROC：SE_Q | 0.651（L27） | 0.706（L34） | |
| 探针验证 AUROC：D | 0.920（L27） | 0.882（L27） | |
| 按需思考：选中 / 成功解析 | 33,507 / 25,220 | 67,038 / 61,647 | ρ = 5% |
| 按需思考截断率 | **24.4%** | 7.9% | 记录 |
| called = 1 的比例 | 3.76% | 4.60% | |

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

## 4. 接下来按方案谁做什么

- **A**：用 `{M}_relevance.parquet` 生成正式 `samples`、`samples_b3`、`samples_b5`（B3 用 `{M}_p0.parquet`），用 `check_interface.py` 验收后交给 B、C，附行数、提交号和 SHA256；继续 A-10 骨干调参（检查点 2：验证 ACC 53%–57%、MCC > 0.03）和 C 的代码审查。
- **C**：先用 `check_interface.py` 验收本包四份 complexity 表；拿到 A 的正式样本后做 C-7（随机复杂度下跑通 CAF，与 B2 相当），再按方案跑主实验、消融（A7 用 `complexity_rho0.parquet`）和显著性检验。
- **B**：完成两个市场的人工质检（每个 20 条，合理率 ≥ 70%）；拿到 A 的正式样本后跑 B-15 基线 B4 和记忆检验（`scripts/run_B_after.sh`，记忆检验需要 GPU），再做 B-16 诊断 5、B-17 成本统计。
- **三人在检查点 2 决定**：CN 的 SE_P 探针验证 AUROC 0.587 < 0.6。按第 14 节风险表，复杂度模块只在有真实复杂度的子集股票上做实验，写成探索性结果。另外 H3 的验收线是 0.70，目前只有两个市场的 D 和 CN 的 SE_Q 达到。
