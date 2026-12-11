# C-1 至 C-4 交接（2026-12-12）

四项已完成。代码在 `c/caf`；先同步此分支，再读取本文。A 按方案审查 C，B 的复杂度代码审查记录位于 docs/review_B_by_C.md（该记录基于 e8b24ec，须与 B 的最新代码对照）。

| 任务 | 交付和证据 |
|---|---|
| C-1 | eval/train.py、数据加载、配置及预测导出；CPU/CUDA 合成训练已通过 |
| C-2 | eval/metrics.py；全仓 72 项测试通过，包含指标及其他模块 |
| C-3 | US 670123×1024、CN 1340717×1024，全量 float16 gte.npy 及完整 hid_index.json；各市场已验收并生成 SHA256 |
| C-4 | scripts/check_interface.py；US/CN 全标题随机复杂度 Parquet 均已生成、回读校验通过 |

最终全量任务于北京时间 **2026-12-12 00:43:43** 结束，最后一次续跑用时约 39 分钟。US 编码累计约 701 秒，CN 约 2078 秒；前者包含此前已保存的分段计算时间，不把本次续跑时间误记为从零总耗时。

## 代码与大文件分别交接

- GitHub：本分支代码、配置、测试、README、本文和 docs/c_delivery_manifest.json。
- 共享网盘/服务器：deliverables/c_stage1/ 下的三个 ZIP 和 C_delivery_manifest.json。当前未上传至外部共享存储，下载链接待用户补充，不能把本机路径当作同学可访问的路径。
- C_US_embeddings.zip 和 C_CN_embeddings.zip：只有该市场的 gte.npy、hid_index.json、gte_meta.json 和包内清单；不包含模型权重或原始新闻。
- C_random_complexity.zip：results/RANDOM_C/{US,CN}/complexity.parquet 及 SYNTHETIC_ONLY.json，只供联调；不能覆盖 artifacts/{US,CN}/complexity.parquet 中 B 的真实输出。

包已按项目相对路径保存，接收方从项目根目录解压，保留 artifacts/ 与 results/ 的层次。包内及外部清单记录文件大小、SHA256、标题指纹、模型 revision、1024 维和 float16 类型。上传/下载后先核对 ZIP 的 SHA256，再解压。

把三个 ZIP 放到准备用于实验的项目根目录后，可用标准 Python 解压（无需另装解压库）：

```bash
python -m zipfile -e C_US_embeddings.zip .
python -m zipfile -e C_CN_embeddings.zip .
python -m zipfile -e C_random_complexity.zip .
```

## 接收验收

在安装依赖的 Python 环境中，从项目根目录运行：

```bash
python scripts/check_interface.py --market US --phase embeddings
python scripts/check_interface.py --market CN --phase embeddings
```

接收方需已有与 A/B 同一版的 company v2 headlines；必须按 hid_index 对齐，不假定矩阵行号等于任意表格的行号。两市场标题指纹及全部文件 SHA256 见清单。

若需验证随机表，--complexity-file 可以传解压后 results/RANDOM_C/US/complexity.parquet 的绝对路径，例如 PowerShell：

```powershell
python scripts/check_interface.py --market US --phase complexity --complexity-file "$PWD\results\RANDOM_C\US\complexity.parquet"
python scripts/check_interface.py --market CN --phase complexity --complexity-file "$PWD\results\RANDOM_C\CN\complexity.parquet"
```

## 下一步分工

- A：审 C 的模块、掩码、初始化与训练协议；收到 B 的 relevance/P0 后生成正式 samples、samples_b3、samples_b5，并交付数量、提交号和校验值。按方案负责骨干调参及对应基线/CAF@B3，使用统一训练口径。
- B：交付真实 complexity.parquet 和默认 0 级路线的 complexity_rho0.parquet，确保完整覆盖这版 headlines；确认审查记录中的问题是否已修复，并交探针和成本结果。
- C：收到正式样本和真实复杂度后先验收，再进行正式主实验、消融和统计。当前的向量与随机表不是正式预测成绩；C-7 的真实数据多种子对照尚未完成。

A/B 先按约定合入 main，再迁移 C 的独立提交并由 A 审查 C 的 PR；不要把基于 B 的整个分支历史误当成纯 C 改动直接合并。
