# AgentPEN 复现实验 · 股票样本与新闻评分的联合核对

先看 [结果报告](report.html) 或 [Markdown 版本](RESULTS.md)。项目基于 [AgentPEN 原文](https://jmlr.org/papers/volume27/25-2175/25-2175.pdf)、[StockNet](https://github.com/yumoxu/stocknet-code) 与 [PEN](https://github.com/Shuqi-li/PEN) 的递推思路独立实现，没有作者的原始权重或样本清单。所有股票涨跌实验均用同一个训练种子 0。正对照另存，不参与选模。

## 直接运行

在解压后的本目录执行。使用 Python 3.12，建议独立虚拟环境，训练及重放在 CPU 上即可完成。压缩包包含训练输入、已选新闻索引、验证与测试逐样本概率、权重、每轮记录、评分直方图和反推结果。复算以下各节无需联网下载原始新闻、Qwen 或 GTE。依赖安装需要可用的软件源或本地环境。macOS 与 Linux 均可运行，资源统计使用 Unix 的 resource 模块。

```bash
python -m pip install -r requirements.txt
python verify.py
python check_inputs.py
python align.py
python evidence.py results
python probes.py results
python novel.py results
python threshold.py results
python distribution.py
python positive_control.py control --check
python positive_control.py control --readout results
python evidence.py retrospective/results --retro
python probes.py retrospective/results --retro
python sensitivity.py residual --replay-only
python memory_fit.py memory/results --replay-only
```

第一项核验依据随包 SHA256SUMS.txt 检查交付时每份文件。其余脚本会重写派生的汇总与诊断，建议先校验再运行，并在副本上操作。保存的逐样本概率才是评估基准。跨平台重放要求最大误差低于 0.00001 且每条方向相同，个别硬件或依赖版本若触发断言，请保留误差记录。训练时的小数差异还可能让验证集选中不同轮次。

## 从随包输入重新训练

每次训练目标目录都要是新的。首个脚本在 AutoDL 无卡实例上采用 1 线程，只依赖 Python、NumPy、PyTorch 和本目录的 model.py、train.py、experiment.py、paper.json、data 中的 JSON、NPZ 与索引。本次云端版本为 Python 3.12.3、PyTorch 2.14.0+cu130 和 NumPy 2.3.2，全程用 CPU。其余训练用本机 3 线程。训练日志含 DEV、LOCKED 及 EVALUATED，所有对照都锁定后才进入测试。

```bash
python -u experiment.py fresh --threads 1 > fresh.log
python evidence.py fresh
python probes.py fresh
python novel.py fresh
python threshold.py fresh
python -u retrospective_fit.py fresh_retro --threads 3
python evidence.py fresh_retro --retro
python probes.py fresh_retro --retro
python -u sensitivity.py fresh_residual
python probes.py fresh_residual
python -u memory_fit.py fresh_memory
python -u positive_control.py fresh_control
python positive_control.py fresh_control --readout fresh
```

- [analysis_plan.md](analysis_plan.md) 记录主实验的证据标准。[supplement_plan.md](supplement_plan.md) 记录诊断目的。主实验的输入与训练过程不读取 inverse 或 retrospective，训练完成后另在本机使用反推输入进行诊断。主实验在 results，反推训练在 retrospective/results，价格残差在 residual，跨窗口记忆在 memory/results，关键词任务在 control。
- [experiment.py](experiment.py) 中 joint 同时输入价格与入选标题，price 屏蔽全部新闻并走价格回退，text 把价格和历史方向设为常量，swapped 在同一分期、同一截止日且非空槽位数相同的组内随机错开整组标题。单样本组保持原样。每个对照各自从相同初始化起点训练。标题数量和样本资格仍可能包含新闻活跃度信息。
- [model.py](model.py) 实现 RFA 中的多头注意力、DRG 条件变分递推、TAP 时间注意力。Qwen 的相关度、持续时间和受影响股票参与检索，入模的是标题的 1024 维 GTE 向量。五日三列价格用训练集统计量标准化，投影为 128 维查询，标题为键和值。式 4 主版直接取注意力结果再做层标准化。价格残差是单独的实验。无可用标题时退回价格。GRU 隐层和高斯隐变量均为 150，解码器 50。历史四步后验只读已知涨跌，末步采用先验，解码两处隐变量共用同一先验样本，末步 KL 为零。训练重参数采样，评估取条件均值。四头、层标准化、末步处理、KL 退火及训练轮数均是实现选择。
- [train.py](train.py) 使用 Adam，学习率 0.0001，批量 512，分两次 256 累积梯度，辅助任务权重 0.005，12 轮。优先从验证集两类预测占比都不少于 1% 的检查点按 MCC、负交叉熵、较早轮次排序。全不满足时按交叉熵选择。上涨概率严格大于 0.5 才判涨，不按测试期调阈值。
- [evidence.py](evidence.py) 从保存权重另以批量 137 重放，核对标签、验证选轮和指标。配对差使用按 D 汇总、长度 5 个观测日、环形移动区块的 5,000 次自助抽样。固定模型置换在 T、D 和新闻条数都相同且有至少两只股票的组内完成，计算所有交叉配对。4,999 次均匀置换含保留原位的可能，单侧 p 加一修正，按主实验三个市场乘 3。强制替换概率变化仅比较其他股票。旧闻对照在同股中找至少早 10 个自然日、槽位数相同且不共享非空标题向量的最近一次输入。补充版本的检验为探索性。
- [probes.py](probes.py) 屏蔽价格后读取末步解码状态，用训练集中心做股票识别，并与未训练网络、平均 GTE 比较。[positive_control.py](positive_control.py) 用标题关键词命中作为独立任务，不用真实涨跌做标签。冻结表示探针在训练集上拟合固定正则的逻辑回归，只在没有共用训练集标题向量的非空测试样本评估。此处的线性读出和网络自身预测头是两个不同实验。

## 反推和输入

在副本中运行 `python inverse.py` 即可用随包 *_windows.parquet 重做联合搜索。该脚本会重建 inverse 目录的结果表。使用 [inverse/best.csv](inverse/best.csv) 的 mapped_joint 行生成 retrospective。候选输入逐条依赖本地原始归档，随包已经保存这一步的成品。daily_caps.csv 中每个交易日取 1、5、10 条是等概率不放回抽样下的解析期望，不是又抽了一个训练种子。每个交易日的累积概率用不超过分界的记录数与总数的组合数之比计算，五天相乘得最大值分布。绝对收益均值按相应概率加权。

data 与 memory 的 *_keys.csv 是零起始样本索引，D 是 T 之后下一条同股行情，ret 以百分点表示，y 为 ret 严格大于零。*_chosen.parquet 通过 sample、slot 对应 NPZ 中的 lookup，向量存放在 vectors，编号 0 为填充。valid、price、split、y 是价格有效位、价格、分期和方向。分期编号依次为 0、1、2。retrospective 的 *_scoring.parquet 记录参加候选的标题、原分、映射分与入选标记，bin 表示五个输入日期组中的位置。回溯校准使用论文测试期统计，部分规则还按真实收益过滤，不能用于事前预测。没有逐行用结果改写任何新闻分数。

原始输入来自 [AgentPEN-US](https://github.com/Shuqi-li/AgentPEN-US/tree/56dfd1ecc714ff903c7d6c4fc472e0a846be55cd)、用户给的 AgentPEN-US Qwen3-4B 评分，以及 [CMIN 行情和标题](https://github.com/huangama448/agentpen-caf-a/releases/tag/a-data-company-v2)、[Qwen 标注](https://github.com/huangama448/agentpen-caf-a/releases/tag/b-complexity-v2)、[向量缓存](https://github.com/huangama448/agentpen-caf-a/releases/tag/c-stage1-gte-v1)。见 [CMIN 许可](CMIN-LICENSE.txt)。提供的是复算用的处理后输入，不包含原始文本全集、数 GB 的完整向量库、LLM 权重或云端账户信息。

## 可选的原始缓存重建

仅在需要替换原始新闻或分数时运行。使用工作区已有的 SRC、OLD、TMP 三个目录作为参数。SRC/artifacts/US 和 CN 各含 prices.parquet、headlines.parquet、relevance.parquet 及 emb 目录中的 gte.npy、hid_index.json、gte_meta.json。SRC/score/input 下有 AP_prices.parquet 与 AgentPEN-US_Qwen3-4B.parquet。OLD 为上一版 AgentPEN-Qwen-seed0 的 cache、audit 所在目录。TMP 存新编码补集，SRC/score/gte 需要已验证的 thenlper/gte-large 快照。补算需 transformers 4.51.3，本次使用 Apple MPS。其他硬件请在 diagnostic.py 中把额外编码设备改为 cpu，并在 extra.py 增加 --device cpu。输入格式与校验见 windows.py、prepare.py 和 code 目录。

```bash
export PYTHONPATH="$PWD"
python windows.py "$SRC"
python code/extra.py "$SRC/score" "$OLD" "$TMP"
python prepare.py "$SRC" "$OLD" "$TMP"
python prepare.py "$SRC" "$OLD" "$TMP" --persistent
python inverse.py
python diagnostic.py "$SRC" "$OLD" "$TMP"
python distribution.py "$SRC"
python case.py "$SRC/artifacts/US"
python case_memory.py "$SRC/artifacts/US"
python positive_control.py rebuilt_control --extract "$SRC"
```

[report.py](report.py) 读取交付目录中各项结果生成报告。报告文字结合本次数据编写，若更改了样本或模型，请一起修订解读。
