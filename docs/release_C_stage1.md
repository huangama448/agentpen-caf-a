# C-1–C-4 交付：全量 GTE 向量与联调数据

代码来自 `c/caf` 分支；本次交付不表示已合并到 main。

| 任务 | 交付 |
|---|---|
| C-1 | 统一训练与评估框架、配置及 CPU/CUDA 冒烟验证 |
| C-2 | ACC、MCC、F1、自助法、McNemar；全仓 72 个测试通过 |
| C-3 | US 670123×1024、CN 1340717×1024，float16 全量 GTE 向量、hid 索引与模型元数据 |
| C-4 | 13 列接口检查脚本及 US/CN 全量随机复杂度表 |

**随机复杂度表仅用于联调，不是 B 的真实复杂度，不可用于报告正式实验结果。正式股价预测实验仍待 B 的真实复杂度和 A 的正式样本。**

## 下载与还原

下载本 Release 的全部自定义附件到同一个文件夹。GitHub 自动生成的 Source code 可按需下载，或直接拉取 `c/caf`。

CN 原包超过单附件限制，因此拆为 `C_CN_embeddings.zip.part01` 和 `.part02`。这两份不能单独解压。US ZIP 与随机复杂度 ZIP 无需合并。

在下载文件夹执行（只使用 Python 标准库，无需安装额外依赖）：

```powershell
python restore_c_release.py .
```

脚本先检查所有附件 SHA256，再合并 CN 并验证原始 ZIP 的 SHA256；保留两份分片。将三个 ZIP 放到项目根目录后解压：

```powershell
python -m zipfile -e C_US_embeddings.zip .
python -m zipfile -e C_CN_embeddings.zip .
python -m zipfile -e C_random_complexity.zip .
python scripts/check_interface.py --market US --phase embeddings
python scripts/check_interface.py --market CN --phase embeddings
```

向量位于 `artifacts/{US,CN}/emb/`，按 `hid_index.json` 对齐 A 的 company v2 标题，不要按表的当前行号对齐。随机复杂度位于 `results/RANDOM_C/{US,CN}/`，不得覆盖 B 的真实复杂度。

`C_delivery_manifest.json` 记录原包及内部向量的 SHA256、标题指纹、模型 revision；`C_release_assets.json` 记录实际上传附件的大小、SHA256 与 CN 合并顺序。更完整的交接说明见代码中的 `docs/c_handoff_ready.md`。
