# C 实际执行状态

## 最终 C-1 至 C-4 验收

两市场全量 GTE 已于北京时间 2026-12-12 00:43:43 完成且自动验收通过，完整 gte.npy 与 hid_index.json 均存在；job status=complete，各市场 complete_and_validated。US 670123×1024、CN 1340717×1024，float16。C-1 至 C-4 全部完成；下方旧进度、停止及缺权重描述为历史，不表示当前仍有这些阻塞。最新交接用 docs/c_handoff_ready.md 和 docs/c_delivery_manifest.json。正式预测实验尚未运行。

## 全量 GTE 启动记录

全量 US 首轮在已提交 119,040 条向量后，进度 JSON 原子替换遇到 Windows PermissionError，任务已记录并停止。现已为 JSON 发布加入有界重试和唯一临时文件；瞬时失败重试，持续拒绝仍抛出并保留旧检查点。新增两项持久化测试，全仓重新运行为 **72 通过**（失败/错误/跳过均为 0）。已启动从 119,040 条断点恢复；是否完成仍以实时 job JSON 为准，不能把 partial 当作最终向量。

两模型下载与官方权重 SHA256 核验已完成，缓存 revision：US 4bef63f39fcc5e2d6b0aae83089f307af4970164，CN 64c364e579de308104a9b2c170ca009502f4f545。CUDA 各 1000 条测速：US 0.8067099 秒，CN 1.1696287 秒，均为 float16 模型推理、float32 均值池化和 L2 归一化。

全量 `scripts/run_gte_offline.py` 已启动，先 US 后 CN；实际日志为 logs/gte_full_foreground.log，实时 manifest 为 logs/gte_full_job.json。任务会自动执行接口验收与文件哈希，最终 status=complete 才算完成。本文此处是启动时快照，下方“权重未缓存”是历史状态，已解除；正式 CAF 样本/复杂度的缺失尚未解除。

## 最新验收（更新下方历史状态）

用户已明确授权继续检查和编码，随后实际完成：两市场真实接口检查、随机复杂度 Parquet 写入和回读、全仓 70 项 pytest（失败/错误/跳过均为 0）、14 次 CPU 合成 Parquet 冒烟、B2/CAF × 两市场共 4 次 CUDA 合成训练。

| 市场 | 标题 | 临时样本 | 随机表字节数 | 随机表 SHA256 |
|---|---:|---:|---:|---|
| US | 670123 | 100819 | 33486836 | b06de7de416c66b9ae09e53786e006f7cd59da17ac4429e6515e0eff15686531 |
| CN | 1340717 | 261953 | 66982300 | 1caa8558ddbaa3e807827878a07692cd2105ca4544a5986b3f30e773eefc9475 |

随机表在 results/RANDOM_C/{US,CN}/complexity.parquet，同目录 SYNTHETIC_ONLY.json 必须保留。不能替代 B 的真实复杂度。上述合成训练只验证执行链路，不报告正式成绩；微型一轮训练的退化预警不能解释为正式模型效果。

当前阻塞只剩 GTE 权重下载及后续正式输入。工具访问 Hugging Face 被系统拒绝，已准备 scripts/download_gte_models.py 供普通终端只下载官方权重，不读取新闻；完成后再离线编码。C-3 未交付，C-7 的真实数据多种子比较、正式实验和显著性未运行。

证据为 logs/c_stage1_checks.json、logs/c_pytest.xml、logs/c_offline_checks.log、results/SMOKE_C_REAL_PARQUET/verification.json 和 results/SMOKE_C_CUDA/verification.json。下方审批失败是首次尝试的历史记录，本地检查现已成功；GTE 下载失败日志仍不是测速成绩。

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
