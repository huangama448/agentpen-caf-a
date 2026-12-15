# 成员 A 报告分节交付

本包按照 B 本次明确给出的章节清单和老师提供的中文 ACL 模板编写。实验依据为 `a/probe-ext` 的 `b2d0c72`，补充对照事前登记为 `bef9e88`。原扩展实验登记另为 `a1c0677`。本包不等待或代写 B4、U1、U2，也不填写 B/C 尚未交付的数字。

## 合稿入口

保留本包相对于仓库的 `report/member_a/` 路径，将所需分节按下表放入 B 的主文件。分节没有 `documentclass`、没有重设全局章节或表格计数器，不调用 `appendix` 或 `bibliography`。所有标签和引用键均带 A 前缀，便于与 B/C 合并。

| 合稿位置 | 源文件 |
|---|---|
| 第 2 章 | `sections/02_related.tex` |
| 3.2 | `sections/032_probe.tex` |
| 4.1 | `sections/041_data.tex` |
| 4.2 | `sections/042_estimation.tex` |
| 4.6 | `sections/046_failure.tex` |
| B 统一调用 `appendix` 后 | `sections/a_appendix.tex` |

例如，在方法的 3.1 后写入 `\input{report/member_a/sections/032_probe}`。在实验节内依次引入 4.1 与 4.2，等 B/C 的 4.3–4.5 后再引入 4.6。不要把预览驱动文件中的 `setcounter` 复制进小组主文件。

将 `references_a.bib` 与 B 的文献库合并，或由 B 在唯一的 `bibliography` 命令里同时列出该文件。共 16 条记录，相关工作实际讨论其中 13 篇，其余支持模型、金融词典和统计方法。`reference_audit.md` 记录原文位置、版本与核对限制。Nature 和 Holm 的原始链接直访曾受阻，已通过可解析的原 PDF 索引核对相关正文。LM 条目核对出版页及摘要，实际词典版本和词条另核 CSV。其他相关工作的原始 PDF 已访问，AgentPEN 另核本地原论文；核对不等于穷尽原文全部实验。

主文件需要老师模板已有的 `amsmath`、`amssymb`、`acl`、`ctex`、`graphicx`、`booktabs`；`tabularx`、`array` 随预览配置提供。使用 XeLaTeX。标题、作者姓名、摘要、统一编号、整体参考文献和 B/C 分节仍由 B 整合。

## 正文篇幅与附录

老师要求完整报告正文不超过 8 页，参考文献与附录不计页数。A-only 预览用编号模拟分节位置，正文和浮动图表约占 4 页，不代表完整小组论文也满足 8 页。B 合稿后必须重新核对总页数。

完整 Holm 144 行按主集/验证子集及三种比较拆为 6 张表，均放附录。全文引用是 LaTeX 自动交叉引用，无硬编码表号。附录包含 A5、全部 S5 控制、迁移、独立复验、案例概率、环境、命令、四个真实 AI 使用案例、未采纳建议及成员分工。若完整正文空间紧张，可将 `a_learning_float.tex` 的引入移到附录，正文仍保留样本量分析和自动图引用。

## 结果口径与必要限制

- 独立复验在新集评估原模型，flip 使用原 D 探针评分；重训主表在新集训练、旧集评估，另训练 flip 分类器，两者分开写。
- 主表 MLP 先逐种子算 AUROC，再求均值和样本标准差；U1 的分数是三种子平均预测概率。不可把两种 AUROC 混写。
- A 的 flip 旧集各 2300 行，D 为 US 2282、CN 2298；B 的 U1/B4 对 flip 也剔除 D 缺失行，所以 cohort 不完全相同。
- Holm 主结论按每个子集 72 项整体校正。95% 区间仍为逐项自助法区间，Holm 用事后中心化双侧自助法 p 值，二者的作用对象不同。
- S5 未通过。正文保留 US flip 和 CN D 的 MLP 均值 0.5607、0.5860。排查不能证明已排除泄漏，也不能据此断定存在泄漏。
- 新旧集 hid 互斥但时期重叠；旧集以前用于训练及选层，原验证 300 条不能叫严格时间外检验。
- 生成前位置不是本文首次提出，SEP 原论文已研究 TBG。Qwen 含公司及方向上下文，而 GTE 仅编码标题，比较结果不能单独归因于推理能力。
- A5 的 CN 阈值和标签未变，不能当作有效扰动。Flesch 为启发式音节近似。失败类型是解释假设，未观察内部推理链。
- AUROC 不能代替固定预算效用、系统节省、价格预测准确率或交易收益；这些由 B/C 对应章节提供。

## 编译与核验

`a_preview.tex` 仅用于独立编译核验，不是小组主文件。`template/` 保留老师的 `acl.sty` 与 `acl_natbib.bst`。`build/` 为本地编译缓存，不参与代码交付。可运行随包的 `compile_member_a.ps1`，再检查预览 PDF。模板已自行设置 `acl_natbib`，不要重复调用 `bibliographystyle`。

`scripts/build_member_a_report.py` 只从冻结结果生成表格、图形与数字清单，不训练模型。`scripts/audit_member_a.py` 对照来源、原预测、引用键及编译日志进行检查。`provenance/` 保留结果源文件 SHA256、实际引用键及数字提取清单。重新生成结果图不会改变实验结论，PDF 元数据时间可能变化。

在仓库根目录可运行 `python scripts/audit_member_a.py --require-build`，该选项要求本地已有编译缓存。只检查数据与源文件时不加该选项即可。审核后提交报告，再用 `python scripts/package_member_a_report.py --output <交付目录>` 打包；打包只纳入已提交文件，不含 `build/`。`upload_member_a.ps1` 供用户手动推送普通分支和上传 Release，上传前核对提交号与 ZIP 哈希，遇到分支冲突会停止。

本机可用 TeX Live 2023，编译命令为 `powershell -NoProfile -ExecutionPolicy Bypass -File report/member_a/compile_member_a.ps1 -XeLaTeX D:\texlive\2023\bin\windows\xelatex.exe -BibTeX D:\texlive\2023\bin\windows\bibtex.exe`。其他机器传入对应可执行文件路径，或在 PATH 已配置时使用默认参数。

文本来源同时保存逐字节与 LF 换行规范化的 SHA256，用于兼容 Windows Git 的换行转换，审计只允许这一种文本差异。Parquet 等二进制文件仍严格逐字节核验。老师的两个样式文件原样保留，其原有行末空格未修改。

## 组员最后审阅

AI 使用说明只记录真实工作和自动核验，不替组员签署人工审查。B/C 的 AI 案例、全组成员姓名与相应责任仍需本人补充。原训练代码的逐函数 AI 标注也应由各模块负责人按课程规范复核，本包新增图表和检查代码已标注 AI 辅助来源。
