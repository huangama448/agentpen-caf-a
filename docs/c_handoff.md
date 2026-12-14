# C 的本次交接（2026-12-11）

更新：用户已把两市场 company v2 ZIP 放到本机。`scripts/receive_a_prepare.py` 已完成清单校验和 artifacts 接收，A 数据传输不再是当前阻塞；以下“未收到数据包”是首次交接时的历史状态。新接收记录见 `docs/c_data_receipt.md`。同时检测到物理 RTX 5060 8GB，但现有 torch 仍为 CPU 版；后续运行需先准备项目独立 GPU 环境。

本地分支：c/caf。基础：B 分支 e8b24ec（包含 A 的 45e397b）。不直接向 main 写入，不代替 A/B 签认，不包含真实结果。

## 本次可以审查

1. `eval/train.py`：C 的统一入口，支持 B0–B7、B6+B7、CAF 与 CAF@B3；训练集类别权重、验证 MCC 早停、预测文件与元数据。
2. `eval/metrics.py`：指标、按 sid 配对、bootstrap、精确 McNemar、三种子投票。
3. `scripts/check_interface.py`：13 列与 ID/类型/概率/Q1 回填的严格校验。
4. `scripts/encode_gte.py`：两市场 1024 维全量向量编码、缓存身份、断点恢复与真实测速入口。gte.npy 完成后才发布；不改变 hid。
5. `models/caf.py`：可信度偏置与方向读法注入；gate 只读四维 c，方向统一 q1，不输入 called/source。
6. `models/c_baselines.py` 与 18 个实验配置：拼接与 A1–A7；保留共同骨干参数和训练口径。
7. `docs/review_B_by_C.md`：B 的阈值规则、非嵌套超参数选择、空理由聚类三项发现。

## 仍需实际交付

- A：company v2 的 US/CN headlines 包及真实文件路径。仓库文档中的 D:/Desktop/Grade4/... 在 C 当前电脑不存在；当前未收到数据包。
- B：真实 relevance/P0（用于正式 cohort）、complexity.parquet 和 complexity_rho0.parquet，以及对应提交号/行数/校验值；审查问题需先确认处理。
- GPU：可用实例/环境和与 B 错开的运行时段。C 本机只有 CPU，未申请或使用 AutoDL 资源。
- 环境：本机缺少 PyArrow、PyYAML、pytest、Transformers，完整安装命令被自动审批阻止；没有声称已通过团队固定环境或全仓测试。核心验证使用现有离线 torch/NumPy/pandas 和标准库 unittest。

## 验证边界

- 单元及联调测试 20 项：全部通过（最终记录见 docs/c_verification.md）。
- 五模型 CPU 训练测试对 Parquet I/O 使用显式模拟，模型前向/反向、优化、早停、checkpoint、CSV/JSONL 输出均实际执行。
- 编码器用单元测试向量验证中断恢复、完整 ID 覆盖及缓存拒绝错配；未运行真实 gte 模型。
- 随机复杂度构造函数已验证；随机 Parquet 文件尚未实际落盘，待 PyArrow 环境执行 make_random_complexity.py。
- C-7 正式检查点要求随机复杂度下与 B2 的种子波动相当，这一结论未验证。合成微型训练不能替代该检查。
- 没有真实复杂度文件、真实 GTE 向量、正式成绩、显著性结论或正式 GPU 成本。

## 下一步顺序

收 A 数据 → check_interface --phase headlines → gte 小规模真实测速 → 与 B 协商 GPU 时间 → 全量编码和验证 → 收 B 正式样本与复杂度 → check_interface --phase all → 骨干验证集 LR 选择 → 主实验/消融。

完整命令见 README_C.md。本地 C 提交可以在 A/B 合入 main 后 cherry-pick 再提 PR；未把基于 B 的整条历史当作已可直接合并的 main PR。
