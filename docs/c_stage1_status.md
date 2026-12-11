# C-1 至 C-4 状态（2026-12-12 核验）

| 任务 | 交付 | 实际状态 |
|---|---|---|
| C-1 | eval/train.py、数据加载与实验配置 | 代码完成；CPU/CUDA 合成训练链路已验证，不代表正式成绩 |
| C-2 | eval/metrics.py 及测试 | 完成；最近全仓回归 72 通过、0 失败/错误/跳过，包含指标和其余模块测试 |
| C-3 | US/CN emb/gte.npy、hid_index.json | **未完成**；US 断点 484704/670123，CN 尚未开始，当前未检测到编码进程 |
| C-4 | 随机复杂度表及 scripts/check_interface.py | 完成；US 670123 行、CN 1340717 行，实际 Parquet 写入和回读校验通过 |

US 的 gte.partial.npy 是预分配的中间文件，大小达到完整矩阵的大小不代表已算完。尚无两市场最终 gte.npy 和 hid_index.json，不能交付或宣称 C-3 完成。旧 job JSON 的 running 是最后写入状态，必须结合进程及断点更新时间判断；本次未发现运行中的 Python，也未发现新的结束异常记录，终止原因未确定。

为使长任务不依赖聊天工具会话，普通 PowerShell 的续跑入口：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\resume_gte_windows.ps1
```

从原断点接着算，不重新下载模型；保持该窗口和电脑运行。完成后自动校验全量覆盖、1024 维、有限非零向量、hid 索引双射，并生成文件 SHA256。

## Git 与大文件

- Git：代码、配置、测试、README、小型汇总表/图、文件清单、路径、行数及 SHA256。
- 共享网盘/服务器：原始数据、headlines/samples/complexity Parquet、gte.npy、hid_index.json、模型权重和 checkpoint。按方案与 .gitignore 不进入普通 Git 提交。
- 当前没有正式预测结果或显著性结论；合成测试指标不能当作主实验成绩上传。
- 随机表详情和校验值见 docs/c_execution_status.md；它们仅用于开发联调，不替代 B 的正式复杂度。
