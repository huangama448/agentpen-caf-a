# 验证记录：作业版成员 A

最新检查点：初始/辅助两组学习率均已实际完成，仍未通过。所选辅助验证ACC52.00%、MCC0.04111、上涨预测49.36%；五次验证预测与运行源码快照已独立核验，详见logs/a_tuning_verification.json。没有测试输出。

## 最新接收与真实六表验证（2026-12-12）

B v2 分片/ZIP/内部表 SHA256、C ZIP/向量/索引 SHA256、标题文本指纹、全量向量有限值及索引双射均通过；四份复杂度表通过 C 的接口检查。证据见 `logs/bc_import_manifest.json`、`logs/c_embedding_receipt.json`、`logs/b_complexity_receipt.json`。

A-9 的六份真实正式表已构建，US 每表99,509、CN每表259,867。全量检查日期、原价窗口和标签、配对cohort、排序、B5删除不补位；六份表同时通过C的样本检查器，记录 `logs/a_formal_c_interface.json`。交接包和SHA256见 `deliverables/a_formal_packages.json`。

更新后全仓测试 **73 passed in 133.82s，0 skipped**，记录 `logs/pytest_a_stage2.xml`。其中真实泄漏检查现已覆盖两市场临时/正式/B3/B5四种视图；模型和打包夹具仍是明确的功能测试，不作为预测成绩。

C模块真实输入初始化检查：128个US验证样本，全关逐元素相同，全开logits最大绝对差0.0001397431，融合序列最大差0.0019019842，新增参数681。审查见 `docs/review_C_by_A.md`。

A-10 的初始两学习率均未满足检查点；随后执行方案第14节规定的窗口内每日涨跌辅助任务，权重固定0.5，不添加未来标签。最新辅助任务及C训练集成的定向测试 **25 passed in 10.31s**，见 `logs/pytest_a_auxiliary.xml`，覆盖梯度、推断等价与验证专用训练流程。真实验证结果另行记录，没有根据测试集调参。

## 最新验证（2026-12-12，B v2 接收准备）

- 运行 `D:\app\anaconda\python.exe -X utf8 -m pytest -q --junitxml=logs/pytest_a_bc_v2.xml`，结果 **47 passed in 32.29s，0 skipped**。
- 新增六项交接测试：relevance/P0 混入额外 hid、同 SID 的标签或价格篡改、审计记录重复与非法填充 day_idx、六表构建/打包/哈希恢复及篡改拒绝、缺少真实 B 输入时拒绝生成。完整构建链路只用隔离测试目录的明确合成夹具验证，不作为真实 A-9 交付。
- 保留并执行真实 US/CN 现有数据泄漏检查；当前真实目录仍只有 prepare/临时样本。
- `scripts/finalize_a_samples.py --mode status` 记录在 `logs/a_bc_readiness.json`：本地缺少 B 的四份 relevance/P0、C 的两个市场 GTE/索引和 C 的源码。incoming 两目录尚为空，未生成真实正式样本或实验指标。
- 最新下载清单和执行入口见 `docs/a_bc_handoff_20261212.md`。不安装插件，不自动下载/上传。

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
- B 的完整相关性、P0、复杂度与 C 的真实 gte/CAF 已接收；B/C 各自后续实验、人工签认及 CN 降级测试覆盖仍待完成。
- 骨干的验证指标、正式两市场三种子成绩、CAF@B3 通用性结果、真实显著性与错误案例。
- C-5 的真实模块数值检查已通过（本文件顶部），C-7 的真实随机复杂度训练对照仍待 C 执行。

## 限制与已报告的阻塞

- 用户已完成原始数据放置；后续下载/上传继续由用户手动操作。
- 旧会话目录权限限制已解除；代码和产物已在用户指定的当前项目内。
- 用户已创建 huangama448/agentpen-caf-a，网页检查为公开空仓库；当前终端网络失败且 `.git/config` 写入被会话沙盒拒绝，未上传、未邀请成员、未代替 B/C 审查。已准备供用户终端运行的明确清单上传脚本。
