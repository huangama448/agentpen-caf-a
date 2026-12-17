> 历史版本归档。下文描述当时的本地包，原始语料、上游仓库、旧缓存和旧检查点须另备。C 接入新模型请从[仓库首页](../README.md)的 Joint 版开始。

# AgentPEN 三组新闻改分实验

同一个随机种子 0，每个数据集保留相同的股票、样本顺序、标签、价格窗口和新闻候选。唯一实验变量是候选新闻的打分与入选规则。每个数据集有原分、历史校准、答案泄漏三次独立训练。新评分是本次研究假设，无法据此反推作者的原始标注。

[测试结果](RESULTS.md) · [各组指标](results/metrics.csv) · [成对变化](results/changes.csv) · [每条样本](results/paired.csv) · [校验记录](results/replay.json)

## 评分如何产生

1. 时间以最后一个已知交易日 T 为界，D 是下一个交易日。每条候选必须在 T 及之前出现且未过期。沿用 v2 的空间记忆，将同一新闻路由至来源股票和 Qwen 列出的受影响股票。跨股转发时沿用来源分数，持续时间按自然日近似。按原始分、日期、是否本股和标识排序，对同日同标题去重。先保留原始分至少 4 的前 30 条作为实验候选。所有版本最终取至少 5 分的前 10 条，缺少新闻时只用价格。Qwen 原分 q 描述相关性，不带涨跌方向。网络接收入选文本的向量，分数影响新闻选择。
2. **raw** 直接按 q 选新闻。两个 CMIN 的所有原分输入，包括选中标识、价格、掩码、标签和逐条向量，都与 v2 比较。AgentPEN-US 先统一处理时间异常，再对照评分。
3. **history** 按 T 将训练日期分成八段。每段只使用训练样本中 D 严格早于该段起点的有新闻记录。验证和测试共用验证开始前冻结的一套校准参数。将每条样本的原分入选向量取平均，中心化后用岭回归预测涨跌符号，惩罚系数 0.25。按同一回归系数给候选标题做投影，以历史入选标题投影标准差归一化，得到 z。以窗口均值预测方向 d，取正负一。新分为 0.6 × q + 2 × (1 + d × tanh(z))。历史不足、无原分入选新闻或方向为零时保留 q。这是假设与历史预测方向相符的新闻更有用的一次试验。
4. **LEAKED_ORACLE** 保留相同的投影与公式，在能校准的样本上用 D 日真实涨跌替换 d。训练、验证、测试都使用答案。它只能检验标签通过新闻选择进入模型的影响，不能作为预测成绩，也不构成理论上界。输出单列在 [泄漏诊断](results/LEAKED_ORACLE/metrics.csv)。[翻转标签检查](audit/label_flip_check.json) 在验证和测试上反转所有标签，检查历史版分数和实际向量是否不变。
5. 历史评分按目标股票和预测时点生成。同一标题在不同样本可以有不同分数。[评分表目录](audit/) 中的 *_scores.parquet 列出每条候选的原分 qwen、新分 recalibrated 和两种入选标记。sample 从零开始，对应 inputs 中索引的行号，slot 是候选位次，hid 连接 cache 下的文章表。原始压缩包没有改写。答案版评分在单独的 LEAKED_ORACLE 目录中。

## 样本和限制

[论文表 1](https://jmlr.org/papers/volume27/25-2175/25-2175.pdf#page=16) 的训练集计数可以匹配，验证和测试计数不同。沿用的索引曾使用实现收益及验证和测试标签汇总计数选择筛选规则。即使历史评分没有读到当期标签，样本本身也有选择偏差。所有结果仅用于复刻诊断。

| 数据集 | 本次训练 / 验证 / 测试 | 论文训练 / 验证 / 测试 | 本次测试最小绝对收益率 | 本次测试平均绝对收益率 |
|---|---:|---:|---:|---:|
| AgentPEN-US | 4971 / 697 / 964 | 4971 / 671 / 984 | 0.648% | 1.615% |
| CMIN-US | 5633 / 638 / 809 | 5633 / 586 / 862 | 1.425% | 2.755% |
| CMIN-CN | 3506 / 894 / 985 | 3506 / 821 / 1040 | 6.659% | 9.323% |

[论文图 7 的说明](https://jmlr.org/papers/volume27/25-2175/25-2175.pdf#page=22)给出 CMIN-US 低相关组平均绝对收益率 1.23%，CMIN-CN 中等及极高相关组为 2.17%、2.44%。在相同收益口径和测试范围下，分组均值不可能低于全部样本最小值。这提示要核对收益定义、样本筛选和图表使用的样本范围。见[收益核验](audit/abs_returns.csv)。

AgentPEN-US 的原标注包含 213,588 条记录，其中 88,600 条的发布时间落在 2023 或 2024 年。若仅按文件日入库，按本实验的原分规则将有 137 / 964 个测试样本选到未来新闻。所有版本都先剔除这批新闻，保留无新闻的样本。清理后 48 个测试样本在原分下没有可用新闻。原候选索引仍可能受文件日的新闻计数影响。见[时间审计](audit/AP_time_summary.csv)。

AgentPEN-US 采用作者预处理的 movement、high_rel 和 low_rel，按原值保留。45,227 条行情里有 39,143 条的 movement 不在 high_rel 与 low_rel 之间。三个字段的归一化基准可能不同，本实验未对其反推复权。CMIN 直接沿用 v2 复权后的价格。两个英文集用 gte-large，中文用 gte-large-zh。AgentPEN-US 补算了 19,264 个精确去重后的候选标题向量。论文以 GPT-3.5-turbo 评分，本实验使用已有 Qwen 结果，未重新调用大语言模型。

## 如何复算

在解压后的项目目录运行。模型和训练主循环与 v2 保持一致。固定种子 0、12 轮、Adam 学习率 0.0001、批量 512、微批量 256，验证集优先选择预测两类各占至少 1% 的轮次，再按 MCC 和交叉熵选择。所有组在测试前完成选轮。严格大于 0.5 判涨。价格残差、最后一步使用先验、选轮规则和改分公式均为这次独立复刻的实现选择。

~~~bash
python verify.py results
python summarize.py results
python audit_rescore.py
python experiment.py rerun
~~~

experiment.py 默认只训练原分与历史改分。需要单独复查泄漏对照时，在一个新的输出目录执行以下命令。

~~~bash
python experiment.py control_run --include-leakage-diagnostic
python verify.py control_run
python summarize.py control_run
~~~

已有 bundles 可直接复跑训练。cache 目录含候选和向量，允许在项目副本中用 python rescore.py 重建评分及训练包。跨平台线性代数和浮点舍入可能导致少量差异。若从全量数据重新准备，参考 candidates.py、encode_ap.py、audit_timing.py 和 audit_returns.py。需要旧版 v2 的两个 CMIN 输入、全量行情和评分、AgentPEN-US 压缩包中的两张表和预处理行情。原始文件的哈希和模型信息见 audit 目录。全量原始库和 GTE 模型本身没有打入压缩包。

[AgentPEN-US 作者数据](https://github.com/Shuqi-li/AgentPEN-US/tree/56dfd1ecc714ff903c7d6c4fc472e0a846be55cd) · [CMIN 行情与标题](https://github.com/huangama448/agentpen-caf-a/releases/tag/a-data-company-v2) · [CMIN 评分](https://github.com/huangama448/agentpen-caf-a/releases/tag/b-complexity-v2) · [CMIN 向量](https://github.com/huangama448/agentpen-caf-a/releases/tag/c-stage1-gte-v1) · [英文 GTE](https://huggingface.co/thenlper/gte-large/tree/4bef63f39fcc5e2d6b0aae83089f307af4970164)

## 原分能不能区分波动程度

参照图 7 做了一个独立的描述性对照。对同一股票，从以 T 结束的五个交易日的首日到 T 之间按自然日取新闻，统计其中最高 Qwen 相关度。无标题单独计数。此处只看本股新闻，未按持续时间、跨股路由和模型前 10 条筛选。表格中括号为样本数，百分数为次日绝对收益率均值。

| 固定测试样本 | 最高分 4 至 6 | 最高分 7 至 8 | 最高分 9 至 10 |
|---|---:|---:|---:|
| AgentPEN-US | 2.411%（5） | 1.617%（615） | 1.578%（194） |
| CMIN-US | 无样本 | 2.518%（168） | 2.817%（641） |
| CMIN-CN | 无样本 | 9.312%（41） | 9.323%（944） |

两个 CMIN 固定测试集没有最高分 6 分及以下的样本。作为对照，保留各自测试时段和测试股票，放开样本的收益率及新闻密度要求，CMIN-CN 的三个均值依次为 1.618%、1.954% 和 2.248%。样本范围会改变观察到的分数与波动关系。该对照没有用于模型训练、选轮或修订预测。它也不能证明 Qwen 标注存在错误，或据此推断原作者如何产生数据。见[完整分组](audit/buckets.csv)及[核验代码](audit_buckets.py)。
