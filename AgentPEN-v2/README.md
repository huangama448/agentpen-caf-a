> 历史版本归档。下文描述当时的本地包，原始语料、上游仓库、旧缓存和旧检查点须另备。C 接入新模型请从[仓库首页](../README.md)的 Joint 版开始。

# AgentPEN · CMIN 两市场复刻

按 [Li 等的 AgentPEN 论文](https://jmlr.org/papers/volume27/25-2175/25-2175.pdf) 及公开 [StockNet](https://github.com/yumoxu/stocknet-code) 和 [PEN](https://github.com/Shuqi-li/PEN) 的递推思路实现。入口为 [train.py](train.py)，网络在 [model.py](model.py)。两个市场都走新闻筛选与时空记忆、跨模态注意力、条件变分递推和时间注意力预测。冻结的新闻标注和向量在输入阶段处理。

[五种子测试结果](RESULTS.md) · [所有种子与混淆矩阵](by_seed.csv) · [重放校验](diagnostics/replay.json) · [验证集输入置换](diagnostics/sensitivity.csv) · [本机验证对照](diagnostics/controls.csv)

## 可复查的边界

- 使用指定的诊断索引。CMIN-US 训练、验证、测试分别为 5,633、638、809 条，CMIN-CN 为 3,506、894、985 条。论文表 1 的训练集数量相同，验证和测试数量不同，缺少作者逐条样本清单。用户提供的原索引使用了实现收益门槛和验证、测试标签汇总信息。它只能用于事后复现诊断。
- 训练输入的新闻相关度、影响天数和受影响股票来自已缓存标注。原文使用 GPT-3.5-turbo，本次缓存由 Qwen 生成。跨股票记忆沿用来源股票的评分。美股使用英文 gte-large，A 股使用 gte-large-zh。未重新调用标注模型。原作者的完整训练程序、逐目标评分和具体种子未取得。
- 网络依据论文公式独立实现。4 个注意力头、标准化、价格残差、最后一步如何构建解码输入、12 轮固定训练预算与选轮规则属于本次实现选择。结果应结合这些差异解读。不能把两组诊断实验视为三套数据的严格论文复现。

## 运行与验证

从此目录运行。已有打包输入时，只需 Python 3.12、NumPy 和 PyTorch。PyTorch 的 CPU 版即可。审计原数据和运行单元测试还需要 pandas 和 pyarrow。命令假设当前解释器具有 [依赖项](requirements.txt)。脚本使用断言检查数据，不要开启 Python 优化选项。

~~~bash
python -m unittest -v test_agentpen
python verify.py runs
python summarize.py --runs runs --output recomputed
python sensitivity.py --runs runs --out recomputed/sensitivity.csv
python evidence.py CMIN-US --seed 0 --split dev --ticker AAPL --day 2021-01-04
~~~

上面的核验脚本读取本次保存的权重。重训请用一个新的输出目录。下列三条命令使用与云端相同的 10 次训练配置。第一条连续执行训练和评估，后两条负责重放和汇总。

~~~bash
python train.py all my_runs --threads 1
python verify.py my_runs --output my_runs/replay.json
python summarize.py --runs my_runs --output my_runs
~~~

仅用验证集做对照时，运行下列命令。每次只更改一个设置，隔离价格残差和末步后验的影响。应避免用测试集选择设置。

~~~bash
python train.py fit trial_primary --threads 3 --seeds 0
python train.py fit trial_nores --threads 3 --seeds 0 --no-residual
python train.py fit trial_posterior --threads 3 --seeds 0 --target-posterior
~~~

## 输入如何产生

T 是输入的最后一个交易日，D 是同一只股票的下一条行情。标签为复权收盘价 D 严格高于 T 时取 1。美股按 D 划分，A 股按 T 划分。所有样本均按指定索引保留，先生成窗口，再读取对应的分组。历史价格向量中收盘价、最高价和最低价均统一至复权口径。最高与最低价分别乘当日 AdjClose / Close，再将三列除以前一日复权收盘价并减 1。美股 6 条历史不足的样本左侧补零。标准化统计量只从训练集有效位置计算，保存在模型权重内。历史涨跌标签取标准化前的收益符号。

新闻以 T 日为截至日。在任何交易日预测后一天时，不再引用日期落在 T 和 D 之间的新闻。日级数据仍无法剔除 T 当天收盘后才发出的消息。新闻相关度至少 5 分，并且 T 仍在新闻生效期间。按原文表 5 的跨窗口记忆示例，未过期的新闻可以在五日窗口前发布。在受影响股票和源股票上检索，按相关度和日期降序、同股优先、ID 升序排列，同日相同文本去重，最多取 10 条。无新闻时走价格投影。美股无空窗口，A 股有 3 个。

[逐行核对](audit_data.py) 独立检查索引、标签、价格、日期、标注有效期及选中向量与原始缓存的对应关系。结果保存在 diagnostics 下的 US_price、CN_price、US_news、CN_news 四份 JSON 中。重建所需大文件来自 [行情和标题](https://github.com/huangama448/agentpen-caf-a/releases/tag/a-data-company-v2)、[新闻打分](https://github.com/huangama448/agentpen-caf-a/releases/tag/b-complexity-v2) 和 [GTE 缓存](https://github.com/huangama448/agentpen-caf-a/releases/tag/c-stage1-gte-v1)。完整包提供训练用的精简 NPZ，不附带全部原始标题和未入选向量。单独从源数据重建时，ARTIFACTS 下需要 US、CN 两个目录，各含 prices.parquet、headlines.parquet、relevance.parquet 及 emb 下的 gte.npy、hid_index.json、gte_meta.json。KEYS_ZIP 和 RAW_CACHE 可以另行指定来校验原始压缩包和独立价格缓存。

~~~bash
python prepare.py "$ARTIFACTS"
python audit_data.py
~~~

## 训练协议

1. 价格序列形状为 5 × 3，先用训练集统计量标准化。10 × 1024 的冻结文本向量投影到 128 维并做层归一化。价格作为查询，新闻作为键和值。将注意力输出和价格投影相加后做层归一化，保留五日变化。在历史不足时屏蔽无效位置的融合输出和时间注意力。
2. 采用宽度 150 的 GRU 与 150 维对角高斯隐变量。历史后验接收已经观察到的涨跌符号。按式 7 把后验条件化限制到历史四步。最后一步训练和评估都用先验，解码器的两个隐变量位置共用该先验值，最后一步 KL 为零。训练重参数采样，评估取均值。解码宽度 50。按式 13–14 用时间注意力汇总辅助预测，训练损失使用式 18–19 的加权目标。
3. 采用 Adam，学习率 0.0001，批量 512，每次最多 256 条累积梯度。末批按实际样本数加权。梯度范数上限为 15。辅助权重 0.005，KL 系数从 0 开始按每次参数更新增加 0.005，最高为 1。这里每个种子仅运行 12 轮，两个市场的更新次数分别为 144 和 84，实际都没有达到系数上限。
4. 两个市场分别使用种子 0 到 4。每次优先考虑验证集预测涨、跌各占至少 1% 的轮次，在这些轮次中按 MCC 最大、交叉熵最小、轮次最早选取。若全部轮次都不满足，按验证交叉熵最小选取并标注。该规则只作用于选轮，不更改预测类别。所有预测均按上涨概率严格大于 0.5 才判涨。
5. train.py all 先完成所有验证集选轮，再逐个重载权重进行测试。不会按测试分数筛选种子。每个 runs/市场/seed_编号 目录包含 best.pt、epochs.json、fit.json、result.json 和 predictions.csv。verify.py 用不同批量和独立的指标算法核对权重、样本、推理结果、ACC、MCC 和 AUC。

## 解释与局限

evidence.py 按股票、预测日、种子输出单条记录的新闻 ID、注意力、历史权重和移除某条新闻后的概率。移除时不补充新文章。只有一条新闻时，移除它会转入纯价格分支。sensitivity.py 在有新闻的验证样本上分别置换价格历史和新闻集合，记录判定改变数。两个工具均用于检查模型依赖的输入，无法证明新闻对真实价格的因果作用。
