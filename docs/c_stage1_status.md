# C-1 至 C-4 状态（2026-12-12 核验）

| 任务 | 交付 | 实际状态 |
|---|---|---|
| C-1 | eval/train.py、数据加载与实验配置 | 代码完成；CPU/CUDA 合成训练链路已验证，不代表正式成绩 |
| C-2 | eval/metrics.py 及测试 | 完成；最近全仓回归 72 通过、0 失败/错误/跳过，包含指标和其余模块测试 |
| C-3 | US/CN emb/gte.npy、hid_index.json | **完成并验收**；US 670123×1024、CN 1340717×1024，全量 float16 向量和完整索引 |
| C-4 | 随机复杂度表及 scripts/check_interface.py | 完成；US 670123 行、CN 1340717 行，实际 Parquet 写入和回读校验通过 |

最终全量任务于北京时间 2026-12-12 00:43:43 完成，logs/gte_full_job.json 为 complete，两市场为 complete_and_validated，全部最终文件已生成且带 SHA256。截图中 C-1 至 C-4 现均完成。具体交付见 docs/c_handoff_ready.md；下载包校验清单见 docs/c_delivery_manifest.json。

仅在需要复查或重跑时使用普通 PowerShell 入口；当前无需再次编码：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\resume_gte_windows.ps1
```

任务已校验全量覆盖、1024 维、有限非零向量、hid 索引双射，并生成文件 SHA256。C-3 编码不是正式股价预测实验；后续主实验仍需 B 的真实复杂度与 A 的正式样本。

## Git 与大文件

- Git：代码、配置、测试、README、小型汇总表/图、文件清单、路径、行数及 SHA256。
- 共享网盘/服务器：原始数据、headlines/samples/complexity Parquet、gte.npy、hid_index.json、模型权重和 checkpoint。按方案与 .gitignore 不进入普通 Git 提交。
- 当前没有正式预测结果或显著性结论；合成测试指标不能当作主实验成绩上传。
- 随机表详情和校验值见 docs/c_execution_status.md；它们仅用于开发联调，不替代 B 的正式复杂度。
