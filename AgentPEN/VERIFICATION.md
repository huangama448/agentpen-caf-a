# 复刻验证记录

## 已运行的部分

在 macOS CPU 上通过 18 项测试，覆盖高斯 KL 与 PyTorch 分布的数值对照、时间注意力逐项计算、各模块梯度、合成信号拟合、空新闻、历史标签、最后一步先验、预测日价格扰动、跨期窗口、标注缓存和 MCC。环境版本与重放哈希见 [checks.json](verification/checks.json)。另用独立的合成数据跑通训练、测试和重放。外部 LLM 请求只用模拟响应测试，GTE 实际使用已有冻结向量，未在线重新标注或重新编码全量新闻。

### 四只股票的真实数据验证

从 huangama448 的 [A 原始特征](https://github.com/huangama448/agentpen-caf-a/releases/tag/a-data-company-v2)、[B 新闻标注](https://github.com/huangama448/agentpen-caf-a/releases/tag/b-complexity-v2)、[C 冻结向量](https://github.com/huangama448/agentpen-caf-a/releases/tag/c-stage1-gte-v1) 取 AAPL、ABBV、ABT、ACN。选择这四个代码是为了用同一个压缩文件前缀快速检查特征映射。原数据来自 [CMIN](https://github.com/BigRoddy/CMIN-Dataset)。B 使用 Qwen3-4B，论文使用 GPT-3.5-turbo。四股以外新闻源对跨股记忆的贡献未纳入。

4,032 条价格、60,698 条新闻。校验标题与向量的 ID 和顺序，移除跨分区边界的 8 个窗口，留下训练 3,000、验证 404、测试 596。所有真实训练都用了 `--val-only`，仅统计测试集规模和标签分布，未用它评估模型。

| 随机种子 | 3 轮内所选轮次 | 验证 ACC | 验证 MCC | 预测上涨数 / 404 |
|---|---:|---:|---:|---:|
| 0 | 1 | 46.78% | 0.0000 | 0 |
| 1 | 2 | 47.03% | 0.0233 | 3 |
| 2 | 2 | 52.48% | 0.0248 | 287 |
| 3 | 1 | 53.22% | 0.0000 | 404 |
| 4 | 1 | 53.22% | 0.0000 | 404 |

均值和样本标准差为 **ACC 50.54% ± 3.34 个百分点，MCC 0.0096 ± 0.0132**。验证集有 215 个上涨样本，始终预测上涨可得到 53.22% 和零 MCC。当前短跑没有显示稳定预测能力。五种子训练从头重复一次，汇总结果一致。另将种子 2 的权重重新载入，预测 CSV、注意力证据和指标文件逐字节一致。详见 [运行参数](verification/us4/run.json) 和 [五次验证结果](verification/us4/summary.json)。

### 40 轮诊断

```bash
python -m agentpen data/US runs/default40 --threads 3 --device cpu --epochs 40 --patience 40 --val-only --seeds 0
python -m agentpen data/US runs/eq7 --threads 3 --device cpu --epochs 40 --patience 40 --final-prior --val-only --seeds 0
```

[默认分支](verification/seed0_40epochs.json) 与 [最后一步仅用先验](verification/seed0_40epochs_final_prior.json) 均执行 240 次更新。两种设置下种子 0 的最佳验证 MCC 都是 0，第 40 轮都只预测上涨。默认分支未加权平均 KL 由首轮约 7.99 降至 0.0022。此现象值得进一步检查隐变量利用率，但这不足以单独确定退化原因。合成信号测试能拟合已知规律，不能作为金融预测能力的证据。

## 作者公开数据的独立检查

[公开仓库快照](https://github.com/Shuqi-li/AgentPEN-US/tree/56dfd1ecc714ff903c7d6c4fc472e0a846be55cd) 有 88 个价格文件，限定时间段及预热期后可用 87 个。对 `tweet/raw` 逐行解析，共 213,588 条原始记录。按纽约时间有 88,600 条的发布日期晚于文件名日期，88,656 条发布于 2015 年之后。这两类存在交集，不能相加。例如 [JNJ 的 2014-01-01 文件](https://github.com/Shuqi-li/AgentPEN-US/blob/56dfd1ecc714ff903c7d6c4fc472e0a846be55cd/tweet/raw/JNJ/2014-01-01.txt#L1) 首条记录标记为 2024 年 8 月。这项检查只覆盖公开原始文件，无法推断作者实际使用了哪些新闻。

转换时取文件日期与纽约当地发布日期中较晚者，16 点及以后发布的新闻先顺延至下一自然日。未建模提前收市。限制可用期为 2013 年 12 月至 2015 年末，留下 124,831 条标题和 45,227 条价格。新闻日期、缺新闻的股票以及数据来源见 [转换记录](verification/agentpen_us_import.json)。

| AgentPEN-US | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| 本实现按价格生成的候选五日窗口 | 34,125 | 3,567 | 5,481 |
| 论文表 1 最终样本 | 4,971 | 671 | 984 |

[窗口统计](verification/agentpen_us_windows.json) 只用价格和分区计算，未套用作者未公布的筛选条件。公开输入与论文最终样本之间存在明显差距。优先核对按股票与预测日标识的样本清单、训练期的新闻可用规则和原始标注。拿到清单后可用 `--sample-index` 校验。避免为了匹配数量随意加收益率阈值或随机抽样。
