# 实验与验证记录

## 功能验证（不是正式实验）

| 记录 | 负责人 | 配置 | 结果 | 备注 |
|---|---|---|---|---|
| 旧详细版初始实现测试 | A/Codex | 单元测试 | 20 passed，2 skipped | 实际 CMIN-US/CN 缺失，所以真实数据测试跳过 |
| 旧详细版合成联调 | A/Codex | 两市场×B0/B1/B2/B3/B5×CPU/CUDA；一轮，validation-only | 20 次运行完成 | 全部合成值，未产生测试集成绩；已被新版共享注意力实现替代 |
| 作业版测试 | A/Codex | 共享手写注意力、通用性接口、运行保护及原有测试 | 30 passed，2 skipped | 真实 CMIN 缺失，两项明确跳过 |
| 作业版合成联调 | A/Codex | 共享手写注意力；两市场×五个 A 基线×CPU/CUDA，一轮 validation-only | 20 次完成 | 不含实际 CAF，不产生测试集成绩，不是正式实验 |

## 正式实验

尚未运行。真实 prepare 样本统计见 `logs/data_stats.json`，这些是未经过相关性筛选的临时样本，不能替代正式主表。尚无 ACC/MCC/F1、p 值和成本结论。开始后每次补充运行目录、负责人、配置、seed、验证选模、测试指标、Git commit 与异常备注。

## 真实数据准备（2026-12-10）

- 当前目录写入检查通过；数据来源提交 `3f571a53b81d8f3ea7b3afb9877bdbdbeae54c97`，MIT 许可。
- 用户确认排除 C、DDpA、SPG、WFC，US 保留 106 只；两项大小写差异显式映射。
- CN 300 组名称/代码以全部具名日期的成交量精确匹配，未使用预处理价格特征训练。
- 为避免 266,551 个小文件读取开销，CN 使用同一记录提交的本地临时归档；生成方法、提交与归档哈希见 `logs/cn_news_archive.json`。
- 原价独立 Decimal 复算、20 条原文核对及样本审计结果见 `logs/real_data_verification.json`；最终测试见 `docs/verification.md`。人工签认仍待完成。
- 完整测试 35 passed in 28.19s、0 skipped，真实 US/CN 泄漏检查均执行。真实临时样本 US 100,819、CN 261,953；每市场 15 条独立价格复算与 20 条源文核对通过。正式 cohort 仍待相关分。
- 数据与骨干开发已推进到等待 B 相关分/P0、C GTE 的节点；未下载模型、未执行外部传输。

## B 字段反馈：company v2（2026-12-10）

- 真实标题追加 company，US 从 raw name 重读，CN 为股票简称。原五列逐行不变、hid 顺序不变；价格/样本/审计 JSONL 不重写，校验值保持一致。
- 完整测试 41 passed in 37.02s，0 skipped；新增公司名来源与缺失拒绝、原标题日期划分、真实 Parquet 列表序列化验证。
- 两市场小规模合成数据的四种样本视图通过新接口预检，明确保存在 SMOKE_COMPANY_V2，不作为正式结果。
- 真实 prepare 的全量字段、日期 split、固定列表和公司名检查随 `audit_real_data_a.py` 更新到 `logs/real_data_verification.json`；数据包按 v1.1_company 重生成，用户手动传输。
