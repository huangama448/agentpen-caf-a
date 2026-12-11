# C 实际执行状态

## 已完成

- 两市场 A company v2 包的 23 项清单校验与数据接收。
- 早期 20 项 C 核心测试通过，范围为合成数据及模拟 Parquet。
- Windows PowerShell 5.1 下环境兼容检查通过。
- torch 2.7.1+cu128、RTX 5060 Laptop GPU，真实 CUDA 张量运算通过。

## 当前执行阻塞

1. 工具内实际数据检查被自动审批拒绝。拒绝理由为：检测到与用户任务无关的 Visual Studio 遥测连接，可能发送未经核实的环境/命令元数据。新增离线检查已拦截 Python 的连接、DNS 和发送事件，并禁用 HF 网络/遥测，但仍收到同样提示；来源尚未确定，不据此断言是数据代码或 PyArrow 导致。
2. GTE 权重未缓存。工具内连接 Hugging Face 被系统以 WinError 10013 拒绝；已停止该次测速进程，未生成真实向量。
3. 本机只有 A 的开发用 samples_tmp，没有 B 的正式复杂度或 A 的正式 cohort，尚不能进行正式 CAF 对照实验。

本地检查日志 `logs/c_offline_checks.log` 仅到 US 检查启动，不能视为验收完成。`logs/gte_benchmark_US.log` 为权重下载失败日志，不能作为 GPU 测速成绩。

## 可执行入口

用户可在普通 PowerShell 运行 `scripts/run_c_stage1_windows.ps1 -NoProxy`。该入口将本地检查、随机复杂度 Parquet、全仓 pytest、双市场合成 Parquet 冒烟、真实 GTE 测速与全量编码串联。准备入口不代表已经执行成功；后续按各日志、文件和检查结果更新本记录。

需同步的代码不包含 artifacts、日志、随机表、向量、模型或虚拟环境；这些大文件仍按研究计划单独交接。
