# 项目框架与协作

本仓库用于 A/B/C 共同开发。所有成员以 [作业版完整方案](研究方案_作业版_复杂度感知融合.md) 为准；旧详细版和论文 PDF 是本地参考资料，不上传。

| 路径 | 用途 | 负责人/当前状态 |
|---|---|---|
| data/build_dataset.py、loader.py | 标题、复权价格、样本、日期审计与读取 | A，已实现 |
| models/backbone.py、attention.py | 简化骨干与全组共享手写交叉注意力 | A，已实现，C 复用 |
| models/baselines.py | B0/B1/B2/B3/B5；B4/B6/B7 由对应成员继续加入 | A 已实现部分不冒充全组全部基线 |
| llm/ | score_relevance.py、forward_hidden.py、sample_subset.py、think_budget.py、提示词与缓存 | B 已交代码（b/llm-complexity），待 GPU 全量运行 |
| complexity/ | semantic_entropy.py、probe.py、merge.py；真实相关分与 P0 接口 | B 已交代码（b/llm-complexity）；数据文件不进 Git |
| models/caf.py | 两部件 CAF、build_model 工厂接口 | C 待实现；缺失时真实通用性脚本报错 |
| eval/train.py、metrics.py、diagnose.py | 全组统一训练、统计与诊断 | C 待实现 |
| eval/memory_test.py | 记忆检验 | B 已交代码 |
| eval/train_a.py、metrics_a.py | A 独立联调适配器，供 C 对接 | A 已实现；不覆盖 C 的统一入口 |
| configs/base.yaml、exp/ | 公共配置和全组实验配置 | A 提供初值；C 维护最终统一配置 |
| scripts/ | A 真实数据准备、基线调度、通用性、检查、上传辅助 | 已实现；run_all.sh 等全组汇总入口由 C 补齐 |
| tests/ | 价格、掩码、注意力、异常输入、泄漏及运行保护 | 已实现；B/C 为新增模块补充必要检查 |
| docs/ | 完整方案、三人任务书、接口、决策、验证与交接记录 | 全组共享；待确认事项如实标注 |
| report/ | A 的 LaTeX 章节和四页展示内容草稿 | A 已提供；C 合稿，不是最终报告/PPT |
| data/raw/、artifacts/、logs/、results/、deliverables/ | 原始数据、接口大文件、缓存、日志、模型结果、传输包 | 留在本地/共享存储，不进 Git；路径与统计写进 docs |

## 三人如何开始

1. 克隆仓库，切到当前 A 工作分支 `a/data-backbone` 阅读实现。A PR 合并后，以 main 为共同基线。
2. B 认领 [B 任务书](成员B_任务书.md)，C 认领 [C 任务书](成员C_任务书.md)，先与 A 确认 [接口](interfaces.md)。
3. 接收 A 的 US/CN 真实数据包后，从项目根目录解压保留相对路径；headline 的 hid 必须保持一致。
4. B 先交 relevance/P0，C 先交真实 GTE；A 再构造正式 cohort 并调参。不要把 samples_tmp 当作正式结果。
5. 各自在 `b/...`、`c/...` 分支开发，提交 PR。审查关系：B 审 A、C 审 B、A 审 C；不能由脚本代替他人批准。

## 当前真实数据范围

US 106 只、670,123 条标题、100,819 个临时样本；CN 300 家、1,340,717 条标题、261,953 个临时样本。四只美股排除、中文标识映射和标题规模差异见 [交接说明](real_data_handoff.md)。人工核对和 B/C 接收确认仍待完成。

## 源码与本地产物的边界

A 执行的数据准备、审计和打包脚本仍属于可复现源码，上传仓库供其他成员查看和复跑；脚本产生的数据、CSV 检查表、逐日 JSONL 审计、缓存、权重和 ZIP 留在本地。共享政策、300 组显式映射、统计摘要、许可说明属于协作信息，随源码上传。

GitHub 不提供空目录；尚未实现的模块以目录 README 和本表说明职责，不创建输出假结果的 Python 占位文件。
