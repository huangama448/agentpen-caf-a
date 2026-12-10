# 验证记录：作业版成员 A

日期：2026-12-10。环境：Windows，Python 3.13.5，torch 2.6.0+cu126，RTX 4050 Laptop GPU。

## 初始实现阶段已实际执行（保留历史）

| 检查 | 命令/方法 | 观察到的结果 |
|---|---|---|
| Python 语法 | `python -m compileall -q data models eval scripts tests` | 通过 |
| 最终测试 | `python -m pytest -q` | **30 passed, 2 skipped**；跳过的是两市场真实数据泄漏检查 |
| 手写注意力 | 与 PyTorch 同权重逐元素比较 | 输出与权重在 2e-6 绝对容差、2e-5 相对容差内一致 |
| mask 与空新闻 | 填充位置注入 NaN/非法 day_idx，检查前向与反向 | 填充不改变输出，不获得权重；空新闻输出零，梯度有限 |
| 可信度接口 | 验证新权重等于旧权重×r 后归一化 | 通过；未代替 C 实现/验收完整 CAF |
| 数据异常 | 未来标题、错股票、错误日期映射、缺失分数、异常 P0、缺失交易日 | 正确拒绝或按规则排除，不静默填值 |
| 合成端到端 | `python scripts/smoke_a.py --device both --work-dir results/SMOKE_A_COURSE` | 两市场×五个 A 基线×CPU/CUDA，共 20 次完成；每次一轮，validation-only |
| 通用性比较 | 正确性已知的人工构造预测对、错配样本 | 差异方向、CI、p 值、McNemar 与错配拒绝测试通过 |
| 正式运行保护 | 临时样本、合成标识目录、缺少 C 的 CAF | 直接拒绝，不产出冒充真实实验的成绩 |

详细合成记录在 `results/SMOKE_A_COURSE/verification.json`；该目录被 Git 排除，不作为论文结果发给其他成员。代码交付包含复现脚本。

## 真实数据阶段

当前目录写入探针通过，真实来源检查、US 106 只范围与 CN 300 组精确标识映射已执行。真实产物审计由 `scripts/audit_real_data_a.py` 生成 `logs/real_data_verification.json`，清单由 `logs/a_prepare_manifest.json` 记录；最终 pytest 输出保存在 `logs/pytest_real.txt`。最终结果见该日志与下方最新记录，不能把早期两项 skipped 当作真实验证通过。

自动审计包含每市场 20 条逐条源文核对、3 股×5 日独立 Decimal 复算、全部样本标签与五日价格向量比较，和原有日期/股票/标题防泄漏检查。原始人工检查表保留，自动复算另存带 `PENDING` 人工签认字段的材料。

此前完整测试为 35 passed。company v2 最新完整测试：`python -X utf8 -m pytest -q --junitxml=logs/pytest_real.xml`，结果 **41 passed in 37.02s，0 skipped**，新增源公司名、缺失名称拒绝、原标题日期划分和真实十元素列表序列化检查。两市场真实产物的泄漏检查均实际执行；`git diff --check` 通过。

company v2 同时检查了明确标识的 `results/SMOKE_COMPANY_V2` 合成开发目录，US/CN 的临时、正式、B3、B5 四种样本均可通过新接口预检（每市场仅 128 个合成样本，不是正式实验）。真实目录只有 samples_tmp，不伪造 samples.parquet。

原始 2,010,840 条真实标题已补充 company，原五列及 hid 顺序全量一致，全部价格、样本和 JSONL 审计文件的 SHA256 保持不变。US company 从 raw name 重读，CN 为原股票简称；全量 split 规则和公司名无缺失由 prepare 预检检查。证据见 `logs/headline_company_upgrade.json` 和最新 `logs/real_data_verification.json`。

真实审计结果：US 670,123 条标题 / 100,819 临时样本，CN 1,340,717 条标题 / 261,953 临时样本；两市场各 15 条原价 Decimal 复算和 20 条源文抽查均通过。CN 标题规模与方案引用数量不符，不能宣称复现了原文表 7；不影响如实交付当前规则下的准备产物，后续需核对来源版本与成本。

## 尚不能验证

- 标题 20 条人工检查、三股五日手算签认；真实 CMIN 格式和自动统计已推进，不再视为数据缺失。
- B 的完整相关性、P0、复杂度与折外预测；C 的真实 gte、CAF 和统一训练框架。
- 骨干的验证指标、正式两市场三种子成绩、CAF@B3 通用性结果、真实显著性与错误案例。
- C-5 要求的“CAF 关开关一致、初始化全开差异 <1e-2”须等 C 的真实模块；当前只验证共享注意力的中性控制接口。

## 限制与已报告的阻塞

- 用户已完成原始数据放置；后续下载/上传继续由用户手动操作。
- 旧会话目录权限限制已解除；代码和产物已在用户指定的当前项目内。
- 用户已创建 huangama448/agentpen-caf-a，网页检查为公开空仓库；当前终端网络失败且 `.git/config` 写入被会话沙盒拒绝，未上传、未邀请成员、未代替 B/C 审查。已准备供用户终端运行的明确清单上传脚本。
