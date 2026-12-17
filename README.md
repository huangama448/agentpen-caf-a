# AgentPEN 复刻基线 · C 开发入口

本分支保留团队依据 [AgentPEN 论文](https://jmlr.org/papers/volume27/25-2175/25-2175.pdf)、[PEN](https://github.com/Shuqi-li/PEN) 和 [StockNet](https://github.com/yumoxu/stocknet-code) 完成的独立 PyTorch 复刻。原作者没有确认样本清单、门槛或权重。**C 从 [AgentPEN-Joint/model.py](AgentPEN-Joint/model.py) 开始**，主实验使用 [data](AgentPEN-Joint/data) 的三份 `*_keys.csv`。保留原基线和历史成绩，在新分支加模型。

[模型接入步骤](#c-怎么接入文本复杂度) · [样本筛选](#样本筛选与时间边界) · [输入及权重下载](https://github.com/huangama448/agentpen-caf-a/releases/tag/repro-agentpen-v1) · [历史实测](AgentPEN-Joint/results/metrics.csv) · [训练日志](AgentPEN-Joint/results/epochs.log)

## 从干净环境开始

推荐 Linux 或 macOS、Python 3.12。下列命令在 CPU 上完成数据和梯度检查，不更新参数。主实验有 3 个数据集、4 个对照、种子 0。复用现成输入不需要部署 Qwen、GTE 或申请云端实例。

```bash
git clone --branch repro/agentpen https://github.com/huangama448/agentpen-caf-a.git agentpen-repro
cd agentpen-repro
git switch -c c/agentpen-text
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r AgentPEN-Joint/requirements.txt
python fetch_joint.py
cd AgentPEN-Joint
python check_inputs.py
```

下载器只依赖标准库。默认下载主实验的 3 个 NPZ，约 148 MB。脚本校验 [Release 资产](release-assets.json) 和 [原始文件](AgentPEN-Joint/SHA256SUMS.txt) 的 SHA-256，遇到不匹配的本地文件会停止。网络受限时从 Release 手动下载需要的资产，给下载命令追加 `--local /path/to/downloads`。

| 目的 | 在仓库根目录执行 | 范围 |
|---|---|---|
| 读数据、修改或重训主模型 | `python fetch_joint.py` | 三个市场的选中向量、价格、标签和分期 |
| 重放主实验 | `python fetch_joint.py --checkpoints` | 另加 12 个主实验检查点 |
| 还原完整 Joint 归档 | `python fetch_joint.py --all`，再执行 `python AgentPEN-Joint/verify.py` | 405 项原始校验记录，含 51 个检查点和诊断材料。请在修改源码之前执行 |

[Joint 原始说明](AgentPEN-Joint/README.md) 的“随包”指 `--all` 还原的目录。旧版的 README 对应当时的本地包。Git 历史不存放大模型权重、原始新闻全集、完整向量库、各早期版本的运行缓存或云端账户文件。

## 样本筛选与时间边界

**正式复刻基线用下表。** [windows.py](AgentPEN-Joint/windows.py) 生成完整的同股交易窗口，[paper.json](AgentPEN-Joint/paper.json) 给出日期与论文汇总数，[prepare.py](AgentPEN-Joint/prepare.py) 的 `cohort()` 用训练期窗口计数寻找最接近论文训练总量的最低新闻条数，冻结后用于验证和测试。标签不参与该门槛计算。

| 数据集 | 新闻门槛 | train | dev | test | 样本索引 |
|---|---:|---:|---:|---:|---|
| AgentPEN-US | 40 | 4,989 | 588 | 979 | [CSV](AgentPEN-Joint/data/AgentPEN-US_keys.csv) |
| CMIN-US | 113 | 5,639 | 478 | 709 | [CSV](AgentPEN-Joint/data/CMIN-US_keys.csv) |
| CMIN-CN | 110 | 3,539 | 1,816 | 1,832 | [CSV](AgentPEN-Joint/data/CMIN-CN_keys.csv) |

1. T 为末个可用交易日，D 为同股下一条行情记录。最后五个交易日构成价格输入。按 D 采用左闭右开的日期区间划分。D 收益严格大于零为 1，其他为 0。缺失或非有限的必要行情会被剔除。不要将 D、ret、y 送入预测特征。
2. 新闻文件日归到严格晚于它的首个交易日。先在 T−4 至 T 的窗口内统计新闻数量，之后做检索。Qwen 相关性至少 5 分，考虑影响股票与持续时间，按分数和日期等排序并按正文去重，每个样本最多保留 10 个标题。日期精度为日，不保证盘中时点。
3. `*_windows.parquet` 是候选窗口，`*_keys.csv` 行号是零基 sample。`*_chosen.parquet` 通过 `sample,slot` 指向入选标题的 hid。NPZ 的 `lookup` 是向量表下标，0 表示填充。不同标题可以共用向量，禁止将向量行号当成 hid。

### 较早的表 1 反推规则仅用于诊断

[原始样本划分说明](split_rules/样本划分规则.md) · [门槛配置](split_rules/rules.json) · [原始 7 文件压缩包](https://github.com/huangama448/agentpen-caf-a/releases/download/repro-agentpen-v1/sample-rules-and-indices.zip)

这套索引用验证、测试的涨跌汇总挑选规则，并按未来已实现收益率筛选样本。它与上表不等价。请勿用它做主实验、调参或声称有样本外提升。仓库提供 [逐日统计](split_rules/daily) 的必要字段，以下命令在根目录即可逐行复核 6,632、7,080、5,385 条旧索引。完整原始数据的提取入口是 [source.py](split_rules/source.py)。

```bash
RAW="$PWD/split_rules/daily" python split_rules/rebuild.py
```

[stage2](stage2) 保存候选样本和作者清单核验逻辑，[infer](infer)、[raw_inference](raw_inference)、[closest_4811](closest_4811) 保存不同阶段的规则搜索与排名。联合反推的 [inverse](AgentPEN-Joint/inverse) 与 [retrospective](AgentPEN-Joint/retrospective) 也只供诊断。主实验不读取这些目录。

## C 怎么接入文本复杂度

建议先保留基线，新增独立模块和实验入口。价格查询、新闻键值、多头注意力、条件变分递推、时间注意力均在本分支的 Joint 版中。与 [旧 c/caf 工程](https://github.com/huangama448/agentpen-caf-a/tree/99e420aeda38225490332f93c166561e4ae2fd3a) 的数据划分及骨干不同。旧 CAF 的成绩不能直接拿来比较，在完全相同的样本、分期和种子下重跑对照。

| 位置 | 接口与修改建议 |
|---|---|
| [prepare.py](AgentPEN-Joint/prepare.py) 与 [source_data/data.py](AgentPEN-Joint/source_data/data.py) | 先固定入选新闻，按市场和 hid 连接新特征。保留来源股票和目标股票的区别。新特征只用训练集中的标题拟合缩放参数。|
| [train.py 的 batch](AgentPEN-Joint/train.py) | 现有 price 为 `[B,5,3]`，news 为 `[B,10,1024]`，mask 为 `[B,10]`。把词数、词汇多样性、依存深度、从句数按槽位组装为可选的 `[B,10,4]`。填充位清零。|
| [model.py 的 InformationFusion.forward 和 AgentPEN.forward](AgentPEN-Joint/model.py) | 在新闻投影和注意力之间接入复杂度模块，保留无标题时的价格回退。先检查关闭新通道时能恢复基线输出。训练用的 target 不得在评估时传入。|
| [experiment.py 的 arm_data 与 rearrange](AgentPEN-Joint/experiment.py) | 保留 joint、price、text、swapped。price 同步屏蔽新通道。swapped 必须对新闻和附加特征使用同一行置换。新增实验用独立输出目录。|
| [evidence.py](AgentPEN-Joint/evidence.py) 与 [probes.py](AgentPEN-Joint/probes.py) | 比较逐样本预测与文本对照。报告 Acc、MCC、AUC 以及实际计时。若需 Macro-F1、推理延迟或显存，另行测量和记录。|

如需重新计算标题特征，CMIN 的原文从 [A 的标题与行情](https://github.com/huangama448/agentpen-caf-a/releases/tag/a-data-company-v2) 读取。配合 [B 的标注](https://github.com/huangama448/agentpen-caf-a/releases/tag/b-complexity-v2)、[C 的完整向量](https://github.com/huangama448/agentpen-caf-a/releases/tag/c-stage1-gte-v1) 使用。两个 CMIN 市场分别按 hid 核查源股票和文件日。AgentPEN-US 用 [独立新闻源](https://github.com/Shuqi-li/AgentPEN-US/tree/56dfd1ecc714ff903c7d6c4fc472e0a846be55cd) 与 [Qwen 脚本](qwen_agentpen)。该市场没有现成的 CMIN 复杂度表。

### C 需要解析标题时

直接运行基线不需要此步。为计算语言特征，根目录新增的 [prepare_c_titles.py](prepare_c_titles.py) 能从原始 ZIP 恢复 Joint **实际选中的标题**，无需重新打分。它会核对每个槽位的来源股票、文件日和标题 ID，再对排序后的 ID、股票、日期和文本计算 [SHA-256](headline-identities.json)。省略 `--out` 时只校验。示例中的 local-inputs 目录已被 Git 忽略，已有文件不会被覆盖。

在仓库根目录先创建目录并设置 A，再按需执行任意一组。前两组对应 CMIN，第三组对应原始 AgentPEN-US。三个 ZIP 保持压缩状态即可。

```bash
mkdir -p local-inputs
A=https://github.com/huangama448/agentpen-caf-a/releases/download/a-data-company-v2

curl -fL "$A/A_prepare_US_company_v2.zip" -o local-inputs/us.zip
python prepare_c_titles.py CMIN-US local-inputs/us.zip --out local-inputs/CMIN-US.parquet

curl -fL "$A/A_prepare_CN_company_v2.zip" -o local-inputs/cn.zip
python prepare_c_titles.py CMIN-CN local-inputs/cn.zip --out local-inputs/CMIN-CN.parquet

curl -fL https://codeload.github.com/Shuqi-li/AgentPEN-US/zip/56dfd1ecc714ff903c7d6c4fc472e0a846be55cd -o local-inputs/ap.zip
python prepare_c_titles.py AgentPEN-US local-inputs/ap.zip --out local-inputs/AgentPEN-US.parquet
```

每份输出只含 `hid,ticker,date,text`，没有预测标签。CMIN-US、CMIN-CN、AgentPEN-US 分别有 26,049、33,872、20,921 个唯一 hid。按 hid 完成解析后，用对应市场的选中表恢复所有样本位置。以下示例只做对齐，不包含复杂度模型。

```python
import pandas as pd

ds = "CMIN-US"
slots = pd.read_parquet(f"AgentPEN-Joint/data/{ds}_chosen.parquet")
titles = pd.read_parquet(f"local-inputs/{ds}.parquet")
joined = slots.merge(titles, how="left", on="hid", validate="many_to_one")
assert len(joined) == len(slots) and joined.text.notna().all()
assert not joined.duplicated(["sample", "slot"]).any()
```

## 复算和新实验

在 `AgentPEN-Joint` 目录下执行。以下两个代码块互相独立。第一个需要 `--checkpoints`，复制结果目录后再重放，避免改写原始表。

```bash
cp -R results fresh_replay
python evidence.py fresh_replay
```

下列命令会真正训练，输出目录须为新目录。更改模型时也要更新新入口的配置和源码校验逻辑。历史结果、测试集预测及诊断对照都不能作为新训练的特征。

```bash
python -u experiment.py fresh --threads 1 > fresh.log
python evidence.py fresh
python probes.py fresh
```

## 旧版自动测试

如要继续维护历史代码，v2 的两项数据测试还需要约 146 MB 的**旧诊断输入**。该选项单独使用，不会改变 Joint 的训练数据。初版测试、样本对齐检查、v2 测试各自从对应目录启动，以免同名模块串用。

```bash
python -m pip install pytest
python fetch_joint.py --legacy-v2
(cd AgentPEN && python -m pytest -q tests)
python stage2/test_alignment.py
(cd AgentPEN-v2 && python -m pytest -q test_agentpen.py)
```

## 版本与来源

- [AgentPEN](AgentPEN) 保存初版 PyTorch 实现、命令行入口与测试。[AgentPEN-Indexed](AgentPEN-Indexed) 使用用户提供的旧诊断索引。[AgentPEN-v2](AgentPEN-v2) 包含 CMIN 多种子实现与数据审计。
- [AgentPEN-Qwen-seed0](AgentPEN-Qwen-seed0) 是评分对照版。只用其中的历史代码和方法说明，涉及真实标签的 oracle 仅作泄漏诊断。[AgentPEN-Joint](AgentPEN-Joint) 是本次交接的主版本，含原训练日志、预测、权重校验和各对照。
- [AgentPEN_StockNet](AgentPEN_StockNet) 与 [ACL18_alignment](ACL18_alignment) 保存 StockNet 对齐与日期检查程序。依赖来源见各目录说明。
- [CMIN 数据源](https://github.com/BigRoddy/CMIN-Dataset/tree/3f571a53b81d8f3ea7b3afb9877bdbdbeae54c97) 及 [MIT 许可](AgentPEN-Joint/CMIN-LICENSE.txt)。[StockNet 许可](AgentPEN/resources/StockNet-LICENSE.txt)。其余数据、代码和模型遵循各自上游的许可与使用条件。本分支不为第三方材料统一授予新许可。
