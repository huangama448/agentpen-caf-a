# agentpen-caf-a

全组三人协作仓库：<https://github.com/huangama448/agentpen-caf-a>。本次本地交付包括共同框架、A 的实现及已接入的 C 代码；各成员源码来源、本地修正和后续实验分别记录。

新成员先阅读 [作业版完整方案](docs/研究方案_作业版_复杂度感知融合.md)、[项目框架与协作](docs/project_structure.md)、[A 任务书](docs/成员A_任务书.md)、[B 任务书](docs/成员B_任务书.md)、[C 任务书](docs/成员C_任务书.md) 和 [接口](docs/interfaces.md)。

成员 A：数据与骨干。唯一实施依据是 **《研究方案_作业版_复杂度感知融合.md》（2026-12-09 作业版）**，不再按旧详细版执行。变更核对见 `docs/plan_changes.md`。

## 当前状态

2026-12-12：**B v2 与 C Stage1 的全部本地交付已校验接收**，C 当前 CAF 源码也已接入并完成本地审查。A 已生成正式 `samples/samples_b3/samples_b5` 六表，每视图 US 99,509、CN 259,867 行，完整审计及 C 接口检查均通过。可直接交给 B/C 的数据包、SHA256、来源和剩余检查点见 [A 本轮交接](docs/a_stage2_handoff.md)。下载/上传继续由用户手动完成。

已实现数据清洗、复权价格特征、临时/正式/B3/B5 样本构造、日期审计、共享手写交叉注意力、AgentPEN-Lite、B0/B1/B2/B3/B5、独立训练适配器、US 骨干学习率搜索、CAF@B3 运行适配与配对显著性比较。

真实 CMIN 位于 `data/raw/CMIN-Dataset`。正式构建入口为 `scripts/finalize_a_samples.py`；B3 按日期取最近十条，P0 过滤属于 B5。A-10 只用 US 验证集比较规定的学习率与方案内辅助任务，检查点未通过前不启动批量主实验。初始化与单元测试不能代替 C-7 的随机复杂度训练对照。CN 探针触发降级且真实复杂度尚无测试期覆盖，不能把全量 CN CAF 当成通过风险验收的结果。

当前项目根目录为：

```text
D:\Desktop\Grade4\深度学习\在 AgentPEN 上引入语义复杂度的复杂度感知融合
```

代码已经位于该目录，内部路径按项目根目录解析，无需再创建一层 `agentpen-caf-a`。

## 环境与测试

已验证环境：Windows，Python 3.13.5，PyTorch 2.6.0+cu126，RTX 4050 Laptop GPU。依赖固定于 `requirements.txt`。这只验证 A 的小网络，不代表 6GB 显存可运行方案默认的大模型任务；全组仍按原计划部署 B 的 24GB 环境。

在项目目录运行：

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/smoke_a.py --device both
```

本机可用解释器为 `D:\app\anaconda\python.exe`。若当前 python 不是这个环境，可用：

```powershell
& 'D:\app\anaconda\python.exe' -X utf8 -m pytest -q
```

smoke 是**合成原始格式数据**的端到端检查：两个市场 × 五个 A 基线 × CPU/CUDA，只跑一轮，不输出测试集成绩。它不用于验收真实骨干的 ACC/MCC 指标。

## 第一步：手动下载数据

原始数据由成员自行下载或从 A 的数据交接包接收，不随 Git 源码上传。数据源：

- 仓库：<https://github.com/BigRoddy/CMIN-Dataset>
- ZIP：<https://github.com/BigRoddy/CMIN-Dataset/archive/refs/heads/main.zip>

解压后将目录重命名为 `CMIN-Dataset`，放在 `data/raw/`，不能多嵌套一层 `CMIN-Dataset-main`。

```text
data/raw/CMIN-Dataset/
  LICENSE
  CMIN-US/news/...
  CMIN-US/price/...
  CMIN-CN/news/...
  CMIN-CN/price/...
```

联网环境也可使用方案命令：

```powershell
git clone https://github.com/BigRoddy/CMIN-Dataset.git data/raw/CMIN-Dataset
```

数据到位后，以下脚本只检查已有目录并记录来源；手动 ZIP 没有 Git commit 时如实记录为未核验：

```powershell
python scripts/download_data.py
```

## 第二步：A 独立完成标题、价格、临时样本

```powershell
python scripts/resolve_cn_tickers.py
python data/build_dataset.py --market US --data-policy configs/us_data_policy.json
python scripts/prepare_cn_a.py
python scripts/check_a_inputs.py --phase prepare
python -m pytest tests/test_no_leak.py -q
python scripts/audit_real_data_a.py
```

输出 `artifacts/{US,CN}/headlines.parquet`、`prices.parquet`、`samples_tmp.parquet`、日期审计和人工核对表；统计进入 `logs/data_stats.json`。

标题接口 v1.1 为 `hid,ticker,date,text,split,company`。US company 保留 raw CSV 的 name，CN 为股票简称；标题 split 按标题自身日期划分。样本 hids/mask 使用长度 10 的原生 Parquet 列表。B 的字段反馈与新包说明见 [company v2 交接](docs/B_交接字段核对_company_v2.md)。已有旧五列真实产物可运行 `python scripts/upgrade_headlines_company_a.py` 补充公司名，脚本先核对原五列和 hid 完全一致，再更新标题，保留旧版备份，不重建价格或样本。

人工要求：每市场抽查 20 条标题；3 只股票各 5 天手算核对价格。另生成逐条源文核对及独立 Decimal 价格复算材料，仍须人工签认。

US 经用户确认排除 C、DDpA、SPG、WFC 及不对应的价格序列，保留 106 只；仅将 `Unp`、`snap` 对齐到 UNP、SNAP。CN 的 300 组映射由所有具名价格日期和成交量精确匹配得到，证据见 `logs/cn_ticker_mapping_evidence.json`。预处理价格只用于身份核验，模型特征仍全部从 raw 计算。

`prepare_cn_a.py` 核对本地 Git 提交与来源记录一致后，从该提交的临时 tar 连续读取，避免打开 26 万个小文件；没有联网。此命令明确读取已提交的源快照，不包含对原始新闻的本地修改；无 Git 元数据或需要读取本地修改时，使用下方的普通目录读取命令。

然后把 headlines 交给 B（相关性与 P0）和 C（gte）；接口见 `docs/interfaces.md`。不猜 CN 公司名和价格文件的对应关系，如不一致，先明确映射，再运行：

```powershell
python data/build_dataset.py --market CN --ticker-map docs/cn_ticker_map.json
```

## 第三步：B 交付相关分与 P0 后构造正式数据

需要 B 提供：`complexity/US_relevance.parquet`、`CN_relevance.parquet`，以及同目录下的 `US_p0.parquet`、`CN_p0.parquet`。

```powershell
python data/build_dataset.py --market US --stage formal
python data/build_dataset.py --market CN --stage formal
python data/build_dataset.py --market US --stage B3
python data/build_dataset.py --market CN --stage B3
python data/build_dataset.py --market US --stage B5
python data/build_dataset.py --market CN --stage B5
python scripts/check_a_inputs.py --phase formal
python -m pytest tests/test_no_leak.py -q
```

缺少相关分、重复 ID、异常概率、未知新闻与未来新闻都会报错，不自动填假分。B3/B5 保持正式样本 cohort。B5 在原十条内过滤，不补位，全删时保留该目标样本。

## 第四步：C 交付 gte 后调参与正式 A 基线

C 交付 `artifacts/{US,CN}/emb/gte.npy` 和 `emb/hid_index.json` 后：

```powershell
python scripts/check_a_inputs.py --phase train
python scripts/run_a.py --mode tune
python scripts/run_a.py --mode baselines
```

tune 仅运行 US、seed=0、学习率 1e-4/3e-4，以验证 MCC 选择，不创建测试 loader。选定结果写入 `configs/a_selected_lr.json`，交给 C 合并到全组 `configs/base.yaml`。不得看了测试结果后自动重调。

baselines 使用同一 LR，跑两个市场、三个种子、B0/B1/B2/B3/B5。B0 为确定性多数类，重复种子只用于统一结果格式。

所有神经网络按方案：batch 512、最多 60 轮、MCC 连续 10 轮不升早停、训练集逆频率类别权重归一化到均值 1、float32、Adam、weight decay 1e-5。临时样本不用于正式成绩。

C 的统一 `eval/train.py` 尚未交付，A 的适配器是 `eval/train_a.py`，不会覆盖 C 的文件。集成时保留相同模型、数据、配置、选模逻辑，之后主表统一使用 C 的框架。

## 第五步：新版 A-14 通用性实验

需要 B 的最终 `artifacts/{US,CN}/complexity.parquet`、C 的实际两部件 CAF。C 按 `docs/interfaces.md` 提供 `models.caf:build_model`，或在其统一框架使用相同配置。

```powershell
python scripts/run_generality_a.py
```

这会使用同一个 `samples_b3.parquet`、同一冻结 LR，跑 CAF@B3 的两个市场 × 三种子。不会把低相关标题从 B3 再过滤掉。统计比较：

```powershell
python scripts/compare_generality_a.py --baseline results/B3_seed0/test_predictions.csv --caf results/CAF_B3_seed0/test_predictions.csv --output results/generality_US_seed0.json
```

上面的运行目录为示意，替换为实际目录。三种子多数投票时，--baseline 和 --caf 后分别传入三个 CSV。输出 1000 次配对自助法 MCC 差、95% CI、单侧 p 值和精确 McNemar 检验，交给 C 汇总。按方案使用样本级 IID 重采样，其日期/股票依赖局限会写入输出。

`run_generality_a.py` 也会从 `results/a_baseline_runs.json` 自动找 B3 对照、检查同一 LR/种子/新版注意力，并在六次训练后输出 `results/a_generality_comparisons.json`（种子 0 和三种子多数投票）。

## 结果与文档

每次训练记录配置、Git commit/dirty 状态、环境、数据校验值、显卡、类别权重、预测上涨比例、逐轮耗时、最佳验证轮和预测 CSV；注意力另存 JSONL，可用 sid 查 hids。

真实 B2 结果产生后，运行 `python scripts/inspect_failures_a.py --market US --run 实际B2运行目录` 导出带原文、复杂度与注意力的错误候选。人工核对原因后再写失败案例，脚本不会自动断言错误原因。

- `docs/a_status.md`：按 A-1—A-18 区分已实现、待数据、待同学交付。
- `docs/caf_review_checklist.md`：新版两部件、掩码及初始化审查要求。
- `docs/experiment_log.md`：功能测试与正式实验分开记录。
- `docs/ai_usage.md`：当前真实 AI 使用记录，B/C 项目等待本人填写。
- `report/a_sections.tex`：A 章节草稿，无捏造结果。
- `report/a_slides_outline.md`：A 的四页展示内容草稿，数据数字待真实统计。

## 上传到已创建的 GitHub 仓库

用户已创建 <https://github.com/huangama448/agentpen-caf-a>（2026-12-10 初次检查为公开空仓库）。上传脚本只按 `configs/github_publish_files.txt` 的明确清单提交共享源码、方案、任务书、接口、配置、测试和报告草稿；不提交原始数据、缓存、权重、检查表或数据交接 ZIP。详见 [上传说明](docs/github_manual.md)。

```powershell
& .\scripts\publish_github.ps1 -DryRun
& .\scripts\publish_github.ps1
```

脚本先初始化远端 main，再推送 `a/data-backbone`；不直接合并工作分支，推送后通过 PR 由 B 审查。B/C 的后续实现也各自走成员分支与 PR。
