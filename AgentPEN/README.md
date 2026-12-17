> 历史版本归档。下文描述当时的本地包，原始语料、上游仓库、旧缓存和旧检查点须另备。C 接入新模型请从[仓库首页](../README.md)的 Joint 版开始。

# AgentPEN 的 PyTorch 复刻

本项目按 [Li 等，JMLR 2026](https://jmlr.org/papers/v27/25-2175.html) 的公式和算法，用 PyTorch 独立实现股票涨跌预测与新闻证据导出。参考了 StockNet、PEN 的递归隐变量、推理分支和时间注意力源码。原有 AgentPEN-Lite 和 CAF 分支保持原样。

**当前进度**　完整预测网络已在真实价格、新闻标注和 GTE 向量上完成训练、验证和权重重放。作者的原始训练实现、逐样本划分和 GPT-3.5 标注未取得。当前结果只能验证代码路径，论文表 2 的指标仍未复现。

- [公式、前作源码和实现取舍](METHOD.md)
- [实际验证结果和数据问题](VERIFICATION.md)
- [模型主体](agentpen/model.py) · [新闻与价格](agentpen/data.py) · [训练与重放](agentpen/run.py) · [LLM 和 GTE 接口](agentpen/features.py)

## 1　直接运行

请在项目目录下执行。以下命令针对已有数据和检查点的本地目录。每次指定一个新的输出目录，以免覆盖已有实验。

```bash
python -m agentpen data/US runs/replay --device cpu --threads 3 \
  --checkpoint verification/us4/seed_2/best.pt --val-only
python -m agentpen data/US runs/us4 --device cpu --threads 3 \
  --epochs 3 --val-only --seeds 0 1 2 3 4
```

第一条命令重放 404 个验证样本，预期 TP 155、TN 57、FP 132、FN 60。第二条独立训练 5 个随机种子。训练和重放全程离线，不会调用大模型。CPU 为已测环境，CUDA 和 MPS 尚未实测。

**使用代码 ZIP 或换机器时**，请使用 Python 3.10 及以上版本。ZIP 不含外部数据和训练权重。可先做离线合成测试，然后下载同一批真实特征并用第二条训练命令生成自己的权重。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
python tools/demo.py runs/demo
python tools/example_us.py data/US
python -m agentpen data/US runs/us4 --device cpu --threads 3 --epochs 3 --val-only --seeds 0 1 2 3 4
python -m agentpen data/US runs/replay --device cpu --threads 3 --checkpoint runs/us4/seed_2/best.pt --val-only
```

`tools/demo.py` 用模拟价格、新闻、打分和单位向量检查训练、保存、测试和重放。真实数据脚本按固定版本下载约 169 MB，要求 GitHub Release 支持 HTTP Range。脚本会检查文件指纹和标题顺序，缓存位于 `.download/`。已有 `data/US` 时跳过下载。

## 2　接入另外的数据

每个数据集使用一个目录。所有代码和日期均用字符串，日期为市场本地的 YYYY-MM-DD。股票代码保留前导零。

| 文件 | 字段或形状 | 说明 |
|---|---|---|
| `prices.parquet` | ticker, date, adjclose, high, low | 原始价格。加 `--adjust-hilo` 时还要 close |
| 同一文件的另一种格式 | ticker, date, movement, high_rel, low_rel | 已标准化的收益率和高低价，直接作为三维输入 |
| `headlines.parquet` | hid, ticker, date, text, company | 唯一新闻 ID、对应股票、可用日期、文本和公司名。company 用于重新标注 |
| `relevance.parquet` | hid, relevance, duration, affected | 相关度 0–10、影响天数 0–30、受影响代码列表或逗号分隔字符串。若有 parse_ok 列必须全部为 1 |
| `emb/gte.npy` | N × 1024 | 和新闻一一对应的冻结向量，支持 FP16 |
| `emb/hid_index.json` | 新闻 ID 到从 0 开始的行号 | 必须为双射。若提供 `gte_meta.json` 内的标题指纹，会一并校验 |

若已有 huangama448 的 A、B、C 产物，可复用 A 的价格、新闻，B 的 `complexity/US_relevance.parquet`（在数据目录中命名为 `relevance.parquet`）及 C 的 `emb/`。复杂度表不具备时空记忆的三个字段。默认重新构造样本，不读取 Lite 的样本表。跨股票标注有两种语义，详见 [METHOD.md](METHOD.md)。

## 3　使用作者的 AgentPEN-US

本地的 `data/AgentPEN-US` 已包含按可用日期整理的价格与新闻，以及日期审计。这里还缺少三个新闻字段和 GTE 编码，不能直接训练。以下前两条命令用于在新机器上重建输入，最后一条只统计候选窗口，无需 LLM 或 GTE。

```bash
curl -fL https://codeload.github.com/Shuqi-li/AgentPEN-US/zip/56dfd1ecc714ff903c7d6c4fc472e0a846be55cd -o author.zip
python tools/agentpen_us.py author.zip data/AgentPEN-US
python -m agentpen.audit data/AgentPEN-US --dataset AgentPEN-US
```

`tools/agentpen_us.py` 直接读 GitHub ZIP，将 `price/preprocessed` 的第 2、4、5 列作为 movement、high_rel、low_rel，读取 `tweet/raw` 的标题、时间和文件日期。公司名来自 [StockNet StockTable](https://github.com/yumoxu/stocknet-dataset/blob/master/StockTable)，可用 `--companies` 指定自己的代码到公司名的 JSON 字典。输入为固定提交，按提交下载和按分支下载的 ZIP 文件名及校验和可能不同。

## 4　可选的文本特征生成

已有完整缓存时无需本节。编码会下载冻结的 GTE 权重。标注命令会将新闻和公司名发送到显式指定的 Chat Completions 服务，使用计费服务会产生费用。下面的本地服务和模型名仅为格式示例。读取密钥的环境变量为 `AGENTPEN_TOKEN`，本地无密钥服务可以省略。

```bash
python -m pip install -r requirements-encode.txt
python -m agentpen.features data/AgentPEN-US encode --model thenlper/gte-large \
  --revision 4bef63f39fcc5e2d6b0aae83089f307af4970164 --device cpu
python -m agentpen.features data/AgentPEN-US annotate \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model YOUR_MODEL --limit 3
```

每个请求按附录 B 表 8 合并三项任务，严格校验 JSON、分数范围和目标代码，失败重试，逐行追加到 `annotations.jsonl`。相同模型和端点再次执行可续跑。`--limit 3` 只新增最多三条。请先检查输出和成本，去掉限制会处理所有剩余记录。模型或提示词变更时应使用新的 `--output`。训练要求所有 ID 都有有效标注。

```bash
python -m agentpen data/AgentPEN-US runs/author --market AgentPEN-US \
  --annotations data/AgentPEN-US/annotations.jsonl --val-only --seeds 0 1 2 3 4
```

## 5　固定实验和输出

- 用 `--sample-index membership.csv` 指定作者或自行冻结的样本清单。必须有 `ticker,as_of,forecast_date,split`，可增加 `y` 交叉校验。split 取 train、val、test。缺失、重复、越界或标签不一致会中止。不会根据标签反推样本。
- `--val-only` 只评估验证集。确定配置和权重后，用同一个数据目录和 `--checkpoint runs/us4/seed_2/best.pt` 在新目录重放，省略 `--val-only` 才输出测试预测。若用了自定义标注或样本清单，重放时也需传相应文件。重放会比较输入文件 SHA-256，并读取检查点上两级的 `run.json`。重新编码 Parquet 也可能改变文件指纹。
- `run.json` 记录数据、参数、版本与切分计数。`summary.json` 汇总各随机种子的均值和样本标准差。每个种子包含 `epochs.json`、`best.pt`、`metrics.json`、`predictions.csv` 与 `evidence.jsonl`。最后一个文件记录命中新闻、影响期、各日交叉注意力与历史四步的时间注意力，便于追踪预测。权重本身无法证明新闻造成涨跌。
- 运行 `python -m agentpen --help` 可查看参数。训练默认 40 轮，验证 MCC 连续 10 轮未严格提高即停止。平局取最早一轮，故单方向预测时可能保留第一轮。多种子实验请显式给出 `--seeds`。

外部数据和公司名按各自来源使用。项目附带 [StockNet 许可](resources/StockNet-LICENSE.txt) 和 [CMIN 许可](resources/CMIN-LICENSE.txt)。第三方新闻和数据包请遵循相应的使用条件。
