# C 本轮交接 · 2026-12-16

基线为 c/caf 的 99e420aeda38225490332f93c166561e4ae2fd3a，源码按该提交归档取得。bc_results/c_commit.txt 记录基线。提交后请用 `git rev-parse HEAD` 给 B 新提交号。分支建议 c/rebuild-training，保留 A、B 的独立工作目录。

## 已交付

- 给 A 和合稿人看 [复核结果及正文](bc_results/C_review.md)。18 份美股测试预测、A 正式窗口、B 调用表均从真实 Release 读取。核对过压缩包哈希。调用表来自 b-budget-evidence-v1，内部信号版本 b-complexity-v2。
- 给 B 看 [全量计划](bc_results/full_plan.json)、[C7 计划](bc_results/c7_plan.json) 和 [测试日志](bc_results/synthetic/pytest.txt)。历史参数逐项比对、含原 B4 汇总的 7 行结果及 10 项检验复核见 [记录](bc_results/report_check.txt)。B4 旧汇总仅用于检查历史报告。
- Python 3.12.16、Linux CPU、Torch 2.6.0+cpu、PyArrow 19.0.1、pytest 9.2.0，pip check 通过。实际包版本见 bc_results/c_requirements.txt，包含环境其他依赖，安装请用下方精简命令。最终历史检查、主比较、覆盖分析分别耗时 1.94、11.25、4.70 秒，均使用已下载资产。全仓 89 通过、2 跳过，用时 26.34 秒。两项需真实 CMIN。合成 CPU 检查包括两市场 14 次冒烟、子集和全量队列、残缺权重重跑与三种子报告，全部仅用于程序验证。
- 尚缺 A 本轮两市场真实子集、正式清单、B 对应复杂度和 rho0。真实 GTE、抽查余弦、真实 C7 与正式训练尚未执行，当前环境无 NVIDIA GPU。B4 缺失只影响 B4 汇总。未做可选固定权重 P0、CN 测试或重复 StockNet 训练。真实耗时和新指标待实测。

## 在项目根目录运行

使用 Python 3.12 虚拟环境。CPU 安装示例如下，GPU 单独建环境，把第一行改成 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128`，先确认驱动支持。依赖文件保留课程指定的 Arrow 19.0.0，复现此次实测可在安装后升级至 19.0.1。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements_C.txt
python -m pip check
python -m pytest -q
python scripts/smoke_c.py --device cpu --work-dir results/SMOKE_C_NEW
python scripts/stock_review.py check
python scripts/stock_review.py compare c_us_v2
python scripts/stock_review.py coverage c_exposure_v2
python -m scripts.check_c_archive
```

复核脚本按需下载约 300 MB，网络超时时按 bc_results/input_sha256.txt 文件名放到 bc_inputs/。避免使用 python -O。每次复核改用新目录名。历史 C7 原流程用 `python -m scripts.run_c7 --legacy`，依赖旧清单及旧数据，勿用于本轮。

## A、B 交接格式

以下为 C 侧约定的适配格式，待两位确认。若上游使用不同字段，先按上游清单映射，勿自行猜测样本版本。将 A 的 delivery/course_subset/artifacts_subset 复制到项目根目录，把配套 manifest.json 放到 artifacts_subset 内。全量改为 artifacts。每市场 US、CN 各一目录，有 headlines.parquet 和后续正式 samples.parquet、samples_b3.parquet、samples_b5.parquet。B 放入同批 complexity.parquet 和 complexity_rho0.parquet，保留原始来源清单。根据各自发布清单先核验传输文件，程序另记输入哈希。不能使用临时窗口。

A 清单顶层含 scope、version 和 markets。markets 的 US 与 CN 对象均需 headline_hid_text_sha256（scripts.encode_gte.headline_fingerprint），正式训练还需 counts（按 split 的行数）及 sha256（键为三份窗口文件名）。第一批拿到标题即可计算向量。

```bash
python -m scripts.rebuild_c --scope subset --run results/subset_C01 --stage gte --device cuda
```

模型固定为 [US gte-large](https://huggingface.co/thenlper/gte-large/tree/4bef63f39fcc5e2d6b0aae83089f307af4970164) 和 [CN gte-large-zh](https://huggingface.co/thenlper/gte-large-zh/tree/64c364e579de308104a9b2c170ca009502f4f545)。联网或准备相同 revision 缓存。有效 token 均值池化、L2 归一化、512 token、batch 32、FP16 存储。CPU 权重使用 FP32。逐块范数误差不超过 0.002，每市场最多 5 条 FP32 独立重算，余弦至少 0.999，记录最大绝对差。给 A 交各市场 emb/ 下 gte.npy、hid_index.json、gte_meta.json 及运行根目录的 gte_manifest.json。历史规模两市场矩阵约 4.12 GB，另留模型、索引、检查点和日志空间，建议至少 20 GB 空闲，实际按规模调整。CMIN 代码许可见 docs/CMIN_LICENSE.txt，模型和新闻分别遵循对应模型卡、原始来源及 A 交付许可。Git 中不附正文、模型或向量。

可选 incoming/B4/ 放 B4_US.json、B4_CN.json 和 manifest.json。清单 scope、version 同 A，markets 中各市场给出 samples_sha256、sha256（B4 JSON）、counts（各划分 n）。如有逐窗预测，另附 B4_US_val.csv 等，至少 sid、y、prediction 或 pred，清单 predictions 按划分列 CSV 哈希。只读 B4_val、允许的 B4_test，无法验证则标记缺失，不参与配对。

## B 的一条复验命令

```bash
python -m scripts.rebuild_c --scope subset --run results/subset_C01 --device cuda
```

若已完成第一批，可加 `--stage train`。仅 CPU 可用时将设备改为 cpu。新输入或更换设备请分开运行目录。先做 US C7，再做种子 0 的 B2 与 CAF、核对逐行预测后扩展为两市场六组。已验证的运行可复用。随机对照在 C7/random/US，带 SYNTHETIC_ONLY.json。配置在 configs/c_main.json，Adam、辅助任务 0.5、按验证 MCC 选模。全量先看计划，确认真实数据后再按需执行第二条。

```bash
python -m scripts.run_local_queue --scope full --artifact-root artifacts --output-root results/full/main --c7-root results/full/C7 --dry-run
python -m scripts.rebuild_c --scope full --run results/full --device cuda
```

全量另有 6 次 C7；主队列 US 24 次、CN 18 次。CN 始终只用训练和验证窗口。US 仅全量六组输出测试。B4 不占训练种子。复验时查看 terminal_*.txt、main/active.json、每个训练目录的 receipt.json（含大文件哈希）、main/report_*/status.json 和 US_val、CN_val、适用的 US_test 表。B4 迟到时单独运行下列命令。

```bash
python scripts/prepare_b4_reference.py --scope subset --input incoming/B4 --artifact-root artifacts_subset --output results/subset_C01/main/reference
python -m scripts.local_report --scope subset --root results/subset_C01/main --artifact-root artifacts_subset --seeds 0
```

## 课程 AI 使用记录

Codex 基于任务书附录与既有实现完成脚本、补丁、CPU 测试和历史复算。案例为续跑时删除合成运行的 best.pt，保留 metrics.json，test_integration 确认仅残缺任务另建目录。未采纳仅检查指标文件即跳过的旧做法。报告未采用按显著性筛选组合的做法，同时披露覆盖组负差与投票正差。成员 C 请在实际人工核验后据实补充个人贡献及逐项修改记录，本次未代填。

---

# 旧版工作记录（以下命令与状态仅供历史追溯）

# 成员 C：训练评测、接口、向量与 CAF

## C-1 至 C-4 已完成（2026-12-12）

最终全量向量于北京时间 2026-12-12 00:43:43 完成并验收：US 670123×1024，CN 1340717×1024，float16，索引完整。C-1/C-2/C-3/C-4 现均完成，全仓 72 项测试通过。当前交付以 `docs/c_handoff_ready.md`、`docs/c_stage1_status.md` 和包校验清单 `docs/c_delivery_manifest.json` 为准。以下逐次尝试、未完成和中断描述是执行历史，不代表当前交付状态。正式预测实验尚待 B 的真实复杂度和 A 的正式样本。

2026-12-12 再核验：C-1/C-2/C-4 已完成，C-3 未完成；US 断点 484704/670123（约 72%），CN 尚未开始，编码进程已停止且结束原因未记录。为避免把旧 running 状态当成实时进度，以 docs/c_stage1_status.md 为本次状态快照。普通 PowerShell 运行 `scripts/resume_gte_windows.ps1` 可从现有断点续跑；保持窗口开启，完成后自动验收。下方“已启动”是历史记录，不能当作全量已完成。

GTE 更新：两市场权重已缓存且与官网 SHA256 一致，US/CN 的各 1000 条 CUDA 离线测速均通过。全量离线任务已启动，顺序 US→CN，入口 `scripts/run_gte_offline.py`；实时状态为 `logs/gte_full_job.json`，当前运行日志为 `logs/gte_full_foreground.log`，各市场断点为 `artifacts/{US,CN}/emb/gte_progress.json`。该段仅记录启动，不表示全量完成；只有 job status=complete 且各市场 complete_and_validated 才算 C-3 交付。任务结束会自动校验全量向量和 hid 索引，并在 job JSON 中保存各产物 SHA256。

测速裸推算 US 约 9 分钟、CN 约 26 分钟，不含完整标题分布、写盘、加载与验收开销。以实际全量进度为准。全部编码只用本地权重，不再下载，不上传新闻。中断后可重新运行同一个入口，OS 文件锁避免重复启动该任务；向量文件完成前只保留 partial。

最新验收：用户明确授权继续后，两市场标题与临时样本检查、两份全量随机复杂度 Parquet 写入及回读通过；全仓 pytest **70 通过、0 失败、0 跳过**；双市场 14 次 CPU 合成 Parquet 冒烟和 B2/CAF 共 4 次 CUDA 合成训练通过。当前 GTE 权重未缓存，不把合成训练当成正式成绩。当前状态见 `docs/c_execution_status.md`，下方旧审批失败描述为历史记录。

工具访问 Hugging Face 被系统拒绝，需要在普通终端先下载权重（此命令不读取新闻）：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 '.\scripts\download_gte_models.py' --no-proxy
```

两模型缓存完成后，编码脚本可加 `--local-files-only` 在本机 GPU 运行。

若普通终端直连 huggingface.co 仍超时，可显式选第三方国内镜像（不是代理）：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 '.\scripts\download_gte_models.py' --no-proxy --mirror
```

`--mirror` 仅更改本进程 HF_ENDPOINT，禁用隐式 token，snapshot_download 明确 token=False，不读取或上传新闻。下载的 model.safetensors 须与发布者官网文件页的 SHA256 一致才写“缓存完成”记录：US `4b13b8593311201737b0acaa24f33c39e2d07953e5ba13fc6ff0c6242d13e1b5`，CN `b76b3c6111f02e4e0fab4a620fff21531d364b3e09de536df12ed9d8c75dfb34`。哈希来源分别为 [US 官方文件页](https://huggingface.co/thenlper/gte-large/blob/main/model.safetensors) 和 [CN 官方文件页](https://huggingface.co/thenlper/gte-large-zh/blob/main/model.safetensors)。这不表示第三方端点或完整下载已在本机验证成功。

最新环境状态：`scripts/check_torch_windows.py --phase cuda` 已实际通过，torch `2.7.1+cu128`，RTX 5060 Laptop，GPU 张量运算通过。依赖安装阻塞已解除。

工具环境中的真实检查被自动审批中止，即使 `scripts/check_c_offline.py` 已设置 Python socket/DNS 审计拦截、HF 离线和遥测关闭，仍检测到未知来源的 Visual Studio 遥测连接；没有继续重复该检查。GTE 首次取权重时，连接 Hugging Face 又被操作系统拒绝（WinError 10013），已停止重试。未完成的数据检查、随机表与编码不能计为成功。

普通 PowerShell 的统一启动入口（用户选择直连）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_c_stage1_windows.ps1 -NoProxy
```

它在普通终端启动独立项目 Python，先跑禁止 Python 网络/DNS 的本地检查，再从官方发布者下载权重并编码；不依赖工具环境的网络权限。不修改系统代理，退出时恢复临时环境变量；日志自动保存在 `logs/c_stage1_时间.log`。`-ChecksOnly` 只做检查，`-BenchmarkOnly` 检查后只测速。当前 `scripts/run_c_stage1_windows.ps1` 仅完成 PowerShell 语法检查，没有声称此完整流程已经跑完。

已收到 `A_prepare_US_company_v2(1).zip` 和 `A_prepare_CN_company_v2(1).zip`。通过 `scripts/receive_a_prepare.py` 核验每包全部 23 个清单文件，只接收 artifacts 中的数据，不覆盖仓库代码、文档或 hid。具体记录见 `docs/c_data_receipt.md`。

本机检测到 RTX 5060 Laptop 8GB，但原有 torch 为 CPU 版，且缺 PyArrow/Transformers。为避免混用其他作业环境，准备了项目独立 `.venv` 的安装脚本；此脚本尚需在普通 PowerShell 执行，不能把“准备好脚本”计作“依赖已装好”。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_c_windows.ps1
.\.venv\Scripts\python.exe -X utf8 scripts/run_c_stage1.py
```

第二条依次执行真实标题/临时样本检查、两市场全量随机复杂度 Parquet 的写入和回读检查、20 项单元测试、双市场真实 Parquet I/O 冒烟，以及先 US 后 CN 的 GTE 测速和全量编码。只需前面检查可加 `--skip-encoding`，只测速可加 `--benchmark-only`。GTE 使用 float16 模型推理、float32 均值池化与归一化、float16 磁盘缓存，最大长度仍为 512；该精度进入缓存身份，避免与旧缓存混用。

PyTorch 大包下载修复：本机 pip 26.2.2 在下载续传用尽后，`network/download.py` 会在文件仍处于 `with open(..., 'wb')` 内时执行 `os.remove`，可直接触发 Windows 文件占用错误。该错误不能据此归因于另一份安装进程。新入口先用系统 curl 将官方文件续传到 `artifacts/install_torch/`，按官方索引的 SHA256 校验后才交给 pip 本地安装；curl 每次退出后才重试，部分文件保留，当前 Windows HTTP 代理仅用于该脚本。未运行下载、安装或声称 GPU 已通过验证。

Windows PowerShell 5.1 的原生参数传递会丢失 Python `-c` 内嵌双引号，曾导致 `NameError: P`。安装前后的检查已改用 `scripts/check_torch_windows.py`，不再传内嵌 Python 代码。已实际通过系统 Windows PowerShell 5.1 的 `install_torch_windows.ps1 -CheckOnly`：Python 3.12.16、64 位、wheel_compatible=true；这项检查不联网，不表示完整下载或 CUDA 已通过。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install_torch_windows.ps1
```

用户选择直连时，加 `-NoProxy`：跳过系统代理读取，curl 显式 `--noproxy '*'`，pip 阶段在当前进程临时使用 `NO_PROXY=*` 后恢复；不会修改系统代理。`-NoProxy -CheckOnly` 已通过 Windows PowerShell 5.1 的本地预检，直连网络的速度与可达性仍以真实下载为准。

安装源只有 PyPI 和 PyTorch 官方 CUDA 12.8 源；PyTorch 2.7.1 安装指令依据 [官方历史版本文档](https://pytorch.org/get-started/previous-versions/)。模型权重来自官方发布者 `thenlper/gte-large` 和 `thenlper/gte-large-zh`，仅加载 safetensors，不运行远程模型代码。

`artifacts/`、`logs/`、`results/` 和 `.venv/` 均不进入 Git。完成前不可将 C-3 或 C-4 的文件产物标为交付。

本分支 `c/caf` 建立在 B 的 `e8b24ec` 上，继承 A 的数据与骨干，不直接修改 main。当前是可审查的本地实现；未推送或提交 GitHub PR。A/B 合入 main 后，C 的独立提交可 cherry-pick 到 main 再提 PR。

## 实现范围

| 任务 | 文件 | 状态 |
|---|---|---|
| C-1 | `eval/train.py`、`data/c_dataset.py` | 统一训练入口；训练集权重、验证 MCC 早停、固定 checkpoint 后评测 test、元数据与注意力导出 |
| C-2 | `eval/metrics.py` | ACC/MCC/F1/涨比例、SID 对齐、配对 bootstrap、精确 McNemar、三种子多数投票 |
| C-3 | `scripts/encode_gte.py` | 全量编码/测速/续跑脚本；尚无真实向量 |
| C-4 | `data/contracts.py`、`scripts/check_interface.py`、`scripts/make_random_complexity.py` | 13 列校验及随机表生成器；纯函数测试通过，实际 Parquet 落盘尚待可用依赖环境 |
| C-5 | `models/caf.py` | 两部件与严格开关；初始化/掩码/梯度/metadata 排除测试通过 |
| C-6 | `models/c_baselines.py`、`configs/exp/*.yaml`、`scripts/run_all.sh` | B6、B7、联合拼接、CAF/CAF@B3 与 A1–A7；18 份可读配置 |
| C-7 | `scripts/smoke_c.py` | 双市场合成 Parquet 冒烟入口；本机已用显式模拟 Parquet 读取执行五模型 CPU 训练，不能算真实实验或完整 Parquet 端到端验收 |
| C-8 | `docs/review_B_by_C.md` | 三项审查发现，阈值/空理由最小复现已执行；未批准 PR |
| C-9/C-12 | `eval/report_c.py`、`eval/compare.py` | 正式结果汇总/绘图与配对显著性入口；等待真实预测 |

## 当前接口口径

- 复杂度输入严格为 `[s_hat_P,s_hat_Q,d_hat,relevance/10]`，4 维。
- 方向严格使用 `[q1_up,q1_down,q1_unc]`；B 已把未调用标题回填为 P0。
- **called/source 不作为模型输入**。原方案及 A 的旧 CAF 审查清单中 `[c;called]` 的五维门控不再作为本次实现依据。按用户转达的最新 B 约定，门控为四维 c。
- 方向注入在投影后的 V；可信度偏置在缩放后的 QK 分数上，随后统一 softmax。
- 可信度最后层权重=0，偏置 inverse-softplus(1)；epsilon=1e-4。读法门控权重=0、bias=-3。方案未规定 W_delta 初始化，本实现使用 std=.01 的小非零正态初始化以保持初始残差小，同时保留门控梯度；未将 alpha 改成零。
- A3 的固定 alpha 采用 .5，是方案未指定数值处的显式默认值，记录于配置。正式试验前统一确认，不为不同结果另调。
- A6 在每个市场**各自的 train/val/test 划分内**打乱四维复杂度与 hid 的对应，方向、cohort 与标题选择不变，不跨时间划分搬移测试特征。
- 不预设 CAF 一定优于拼接；H1/H2 是待检验假设。gte 向量也包含上下文语义，不能把它描述成只能理解字面；禁止输出分析也不等于证明 LLM 没有进行内部推断。

## 环境

在已有 PyTorch 环境中安装 `requirements_C.txt`，或复用团队 AutoDL 环境。C 的测试可使用标准库 unittest，无须先装 pytest：

```bash
python -m unittest discover -s tests -p test_c_core.py -v
pytest -q
```

本机实际验证环境为 Python 3.12、torch 2.9.1+cpu、NumPy 2.5.4、pandas 3.0.1；与团队固定环境不同，不能据此声称已通过团队环境全仓回归。本次 pip 安装被自动审批阻止（出现非预期 Visual Studio 遥测连接），没有绕过限制重新联网安装。已有离线 torch 环境用于核心测试；完整 Parquet/GTE/pytest 环境仍待接入。B 的现有脚本与要求不受本实现替换。

## 拿到 A 的包后

把 company v2 的 US/CN 包解到本仓库，形成 `artifacts/US/headlines.parquet` 与 `artifacts/CN/headlines.parquet`。先验证标题，不改 hid：

```bash
python scripts/check_interface.py --market US --phase headlines
python scripts/check_interface.py --market CN --phase headlines
```

### C-3 全标题向量

先与 B 协商 GPU 时间，用 1000 条做真实测速，不先照旧预算启动：

```bash
python scripts/encode_gte.py --market US --benchmark-only --benchmark-count 1000 --device cuda
python scripts/encode_gte.py --market CN --benchmark-only --benchmark-count 1000 --device cuda
python scripts/encode_gte.py --market US --device cuda --batch-size 32
python scripts/encode_gte.py --market CN --device cuda --batch-size 32
python scripts/check_interface.py --market US --phase embeddings
python scripts/check_interface.py --market CN --phase embeddings
```

默认模型 US=`thenlper/gte-large`，CN=`thenlper/gte-large-zh`；attention-mask mean pooling 后 L2 归一化。可用 `--model /local/model/path --local-files-only` 使用已下载权重。GPU 无法访问时不自动改模型或抽样。

输出 `emb/gte.npy`（全量 1024 维、默认 float16）、`emb/hid_index.json`、`emb/gte_meta.json`；支持断点续跑，缓存身份包含有序 hid/text 指纹、模型 revision、pooling、长度、dtype。company-only 扩展不会迫使同一 hid/text 重算。全部完成才发布 gte.npy；中断时只保留 partial 与进度。以 A 当前 2,010,840 条估算，仅 float16 向量约 4.12 GB（3.84 GiB），需额外预留临时与索引空间。

### C-4 合成联调

```bash
python scripts/make_random_complexity.py --headlines artifacts/US/headlines.parquet --output-dir results/RANDOM_C/US
python scripts/smoke_c.py --work-dir results/SMOKE_C
```

随机表在独立目录并带 SYNTHETIC_ONLY 标记；不会覆盖 B 的真实 complexity 或改变正式标题 ID。第二条生成双市场小型合成夹具并执行一轮联调，结果永远不进入主表。

### 正式训练

拿到正式 samples、真实复杂度和真实 gte 后先检查：

```bash
python scripts/check_interface.py --market US --phase all --sample-file samples.parquet
python scripts/check_interface.py --market CN --phase all --sample-file samples.parquet
```

先只用 US/B2/seed0 验证集比较两种学习率；选定后所有模型共用，同步 A 的基线：

```bash
python eval/train.py --config configs/exp/b2.yaml --market US --seed 0 --validation-only --learning-rate 0.0001
python eval/train.py --config configs/exp/b2.yaml --market US --seed 0 --validation-only --learning-rate 0.0003
# 将依据验证 MCC 选定的同一 LR 传给全部正式运行：
bash scripts/run_all.sh --learning-rate 0.0001
```

不要用测试分数选择 LR、checkpoint 或 CAF 开关。A7 使用 B 另交的 complexity_rho0.parquet，不在加载时临时改预算。B3/CAF@B3 严格使用同一 samples_b3。

每次运行保存 config.json/config.yaml、meta.json（提交号、脏状态、软件版本、数据指纹、参数量与资源）、epochs.jsonl、best.pt、val/test_predictions.csv、val/test_attention.jsonl。注意力导出保留 sid、十个 hids 和 mask，B 的诊断脚本可继续按 sid 对齐；CAF 额外导出 reliability 与 reading_gate。

```bash
python eval/report_c.py --results results --output results/tables --plot
python eval/compare.py --baseline results/<B2>/test_predictions.csv --candidate results/<CAF>/test_predictions.csv --output results/significance_caf_b2.json
```

三种子投票时，`--baseline` 和 `--candidate` 各提供三个预测文件。正式结果汇总默认拒绝合成/仅验证运行，重复同种子时要求明确选择，缺失种子标为不完整。bootstrap 按方案使用样本级配对百分位法，单侧 p 是经验尾概率；不是随机化精确检验，时间/股票相关性属于报告中须披露的局限。McNemar 使用精确双侧二项检验。

`batch_eval_ms_per_sample` 是批量评测摊销耗时，**不是**包含 LLM 的端到端单样本延迟。C-14 的真实 GPU 单样本计时和 B 的成本合表仍待正式环境，不把 CPU 合成检查时长冒充正式成本。
