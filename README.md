# agentpen-caf-a

成员 A：数据与骨干。唯一实施依据是 **《研究方案_作业版_复杂度感知融合.md》（2026-12-09 作业版）**，不再按旧详细版执行。变更核对见 `docs/plan_changes.md`。

## 当前状态

已实现数据清洗、复权价格特征、临时/正式/B3/B5 样本构造、日期审计、共享手写交叉注意力、AgentPEN-Lite、B0/B1/B2/B3/B5、独立训练适配器、US 骨干学习率搜索、CAF@B3 运行适配与配对显著性比较。

**尚无真实 CMIN 原始数据与 B/C 交付，因此没有正式实验成绩，也没有完整交付 headlines/samples。** 合成数据只能用于功能测试，全部保存在明确标识的 `results/SMOKE_A*` 下。C 的 CAF 未提供时，通用性脚本直接报错，不用骨干冒充 CAF。

最终本地位置应为：

```text
D:\Desktop\Grade4\深度学习\在 AgentPEN 上引入语义复杂度的复杂度感知融合\agentpen-caf-a
```

当前会话该目录不可写，代码在 `第五次作业\student\agentpen-caf-a` 临时制作与验证。交付包可手动解压到最终位置，内部路径按项目根目录解析。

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

用户已指定下载/上传由其手动操作。数据源：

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
python data/build_dataset.py --market US
python data/build_dataset.py --market CN
python scripts/check_a_inputs.py --phase prepare
python -m pytest tests/test_no_leak.py -q
```

输出 `artifacts/{US,CN}/headlines.parquet`、`prices.parquet`、`samples_tmp.parquet`、日期审计和人工核对表；统计进入 `logs/data_stats.json`。

人工要求：每市场抽查 20 条标题；3 只股票各 5 天手算核对价格。程序只生成检查材料，不能替代人工签认。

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

## 手动建立 GitHub 仓库

创建私有空仓库 `agentpen-caf-a`，不要初始化 README、许可证或 .gitignore。代码不含原始数据、模型权重和大缓存。保留 A 分支，通过 PR 审查合并，见 `docs/github_manual.md`。
