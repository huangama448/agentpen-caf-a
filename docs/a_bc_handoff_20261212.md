# A 接收 B/C 最新交付（2026-12-12）

## 最新接收结果

用户已放好文件。B 的 18 个分片、两个还原包及内部表 SHA256 全部一致；C 的大文件及内部向量/索引 SHA256、标题文本指纹、全量有限值及索引双射核验通过。源码归档提交为 B `99aca562031172b7fd6d4fca83faf05edd851830`、C `86c75528970cdbceaa284bae6ccb8a401df74909`。C 当前归档包含 CAF，实现审查见 `docs/review_C_by_A.md`。

A-9 正式六表已生成并全量复核：US每表99,509，CN每表259,867；同一市场三表SID/标签/日期/价格完全相同。交接包为 `deliverables/A_formal_US.zip` 与 `A_formal_CN.zip`，哈希见 `deliverables/a_formal_packages.json`，六表及代码指纹见 `logs/a_formal_manifest.json`。A-10初始两学习率及方案第14节固定0.5辅助任务两学习率均已完成，仍未通过骨干检查点；详见 `docs/a_stage2_handoff.md`。总交接包为 `deliverables/A_stage2_handoff.zip`，上传由用户手动完成。

下文保留最初的手动下载说明，其中“等待下载”属于准备阶段历史状态，不能覆盖本段最新结果。

当前阶段：接收流程准备完成，等待用户手动下载。下述远端交付信息来自用户转达；在本地校验之前，不记作本地验收通过。下载、上传均由用户手动操作，不安装 GitHub 插件。

## 一、需要下载的文件

项目根目录：`D:\Desktop\Grade4\深度学习\在 AgentPEN 上引入语义复杂度的复杂度感知融合`。

| 来源 | 下载内容 | 放置位置（相对项目根目录） |
|---|---|---|
| [B v2 Release](https://github.com/huangama448/agentpen-caf-a/releases/tag/b-complexity-v2) | 全部自定义附件：分片、清单、还原脚本等；另下载页面底部 **Source code (zip)** | `deliverables/incoming/B_v2/` |
| [C Stage1 Release](https://github.com/huangama448/agentpen-caf-a/releases/tag/c-stage1-gte-v1) | 全部 8 个自定义附件；不需要再下载该 Release 底部的两个源码归档 | `deliverables/incoming/C_stage1/` |
| [C 当前分支源码 ZIP](https://github.com/huangama448/agentpen-caf-a/archive/refs/heads/c/caf.zip) | `c/caf` 分支当前源码 ZIP，用于接入和审查 | `deliverables/incoming/C_stage1/` |

上述两个目录已创建。保持下载文件原名；用户只需放置文件，不必自行执行 Python 命令，不要将源码整包直接覆盖当前项目。若下载到了其他目录，告知实际路径即可。

B v2 是当前版本；不需要再下载 v1。B 说明 relevance/P0 与 v1 完全相同，复杂度和标签等使用 v2；A 会以本地清单及 SHA256 核验这一交付。

C Stage1 已核实的交付范围是 C-1 至 C-4，GTE 为 US 670,123×1024、CN 1,340,717×1024，float16。其 Release 不代表 CAF 已完成；`c/caf` 当前源码是否有 CAF，要以实际下载内容为准。

## 二、A 的接收顺序

1. 读取两份交付的清单与还原脚本；核对分片 SHA256、合并后 ZIP 校验值及内部文件路径，再解压到独立暂存位置。
2. relevance/P0 须与冻结的 headlines 完整一一对应：US 670,123、CN 1,340,717；拒绝重复、缺失、空白、额外 hid，验证相关分和概率范围。标题和 hid 不重建。
3. 将 B 的真实接口数据接入既定路径，真实复杂度用 v2。C 随机复杂度保留在 `results/RANDOM_C/`，不能覆盖真实复杂度。
4. 核对 C 的标题指纹、GTE SHA256、形状、有限值、hid_index 双射和模型 revision；审阅源码差异后接入 C 的统一训练框架与检查器。
5. 优先生成 A-9 正式样本并交回 B/C；不必等待 C 的全部大向量下载结束才开始 A-9。

## 三、三份样本视图的口径

| 文件 | 规则 | P0 是否参与筛选 |
|---|---|---|
| `samples.parquet` | 相关分≥5；相关分降序，同分按标题日期新者优先，最后按 hid 确定顺序，前十条 | 否 |
| `samples_b3.parquet` | 固定正式 cohort；窗口内全部标题按日期取最近十条，不按相关分过滤 | **否** |
| `samples_b5.parquet` | 固定正式 cohort；在 B2 前十条内删除 `abs(p0_up-p0_down)<0.1` 的标题，不补位；全删仍保留样本 | **是** |

这是作业版第 5.5、8.5、10.1 节及已有接口文档的口径。B 交接中的“B3 用 p0”与任务书不符，不能据此把 B3 改成置信度过滤。P0 也供 B4 大模型零样本基线使用。

三份表的 sid、ticker、T、split、y、price_feat 必须完全一致；只改变新闻输入。hids/day_idx/mask 仍为长度十的原生 Parquet 列表，掩码占位 day_idx=0。

## 四、构建、复核和打包入口

以下命令由 A 在真实输入验收完成后运行；当前只有状态检查可执行。

```powershell
& 'D:\app\anaconda\python.exe' -X utf8 scripts/finalize_a_samples.py --mode status
& 'D:\app\anaconda\python.exe' -X utf8 scripts/finalize_a_samples.py --mode build
```

`build` 在两个市场全部输入有效后，依次构建六份真实样本表，执行日期、标签、价格、配对 cohort、B5 不补位等校验，再生成两份本地 ZIP。按已完成阶段记录输出哈希，允许输入和代码完全不变时恢复；拒绝静默重建已冻结 cohort。

预期产物（尚未生成）：

- `artifacts/{US,CN}/samples.parquet`、`samples_b3.parquet`、`samples_b5.parquet` 及各自日期审计。
- `logs/data_stats.json`：各划分样本数、涨跌数量/比例、与原文样本数比较。
- `logs/a_formal_manifest.json`：输入及六表/审计 SHA256、字节数、生成代码快照、Git HEAD/分支/dirty 状态、验收统计。
- `deliverables/A_formal_US.zip`、`A_formal_CN.zip`、`a_formal_packages.json`：由用户手动上传的交接包和整包哈希。

后续复核/重打包：

```powershell
& 'D:\app\anaconda\python.exe' -X utf8 scripts/finalize_a_samples.py --mode verify
& 'D:\app\anaconda\python.exe' -X utf8 scripts/finalize_a_samples.py --mode package
```

未提交代码不能冒称由当前 HEAD 生成。清单保留实际执行源码的 SHA256；最终 Git 提交/上传时补充确切提交号。不要通过重新生成数据来掩盖版本差异。

## 五、A-10 及后续任务

正式样本和 C GTE 接入后，只用 US、seed=0、验证集 MCC 比较 LR `{1e-4,3e-4}`，禁止测试选参。结合 C 统一框架核对 dropout 与骨干规格，记录检查点 2 的 ACC/MCC/预测上涨比例，再冻结全组共享配置。之后执行 A 所属的两市场三种子 B0/B1/B2/B3/B5。

A-13 审查实际 CAF 的两个部件、初始化、共享手写注意力、全占位掩码与 CAF@B3 数据一致性。审查清单见 `docs/caf_review_checklist.md`。源码尚未接收，不能声称审查通过；若 C 当前只完成 Stage1，则如实报告 CAF 缺失。A-14、失败案例、真实结果报告/PPT还需对应实验完成。

## 六、检查点与披露

- 用户转达 B v2：US 人工聚类质检由 15% 改至 75%，CN 为 90%；不能沿用 v1 的 labels/complexity，不代 B 签认其人工质检。
- 最新已知 CN SE_P 探针 AUROC 为 0.587，触发方案第 14 节规则。A 仍生成全量正式 CN 样本用于基线；全量 CN CAF 不能直接作为已经验收的验证性主结果。接收 v2 后核对 AUROC 是否变化，并明确真实复杂度子集、相同 cohort 对照和探索性表述；不能仅把数据中的 source 改成 true。
- v1 报告 US 思考回答约 24.4% 截断，成功 called 比例为 3.76%；这些不是“设定预算 5%”本身。报告须以 v2 交付内的实际统计复核调用、失败及回退，保留限制。
- 截至本次准备时，两个 incoming 目录为空，B/C 接口和 GTE 未接入。尚无真实正式样本、骨干调参或新实验成绩；功能测试生成的数据不作为交付。
