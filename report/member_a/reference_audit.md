# 引用核查记录

本包含 16 条 BibTeX 记录，其中 13 篇用于相关工作，另三条支持 Qwen 实现、金融词典和 Holm 方法。标题、作者及版本以对应原文为准，文内概括不照抄摘要。下列 PDF 页码按文件页序，印刷页码另外标示。在线访问发生在本轮写作期间，不以网页检索时间代替论文出版年份。

| 键 | 核对的原文及位置 | 本文使用的事实与边界 |
|---|---|---|
| a_xu2018stock | [ACL 2018 PDF](https://aclanthology.org/P18-1183.pdf)，首页、模型部分；印刷页 1970–1979 | StockNet 联合文本和价格，随机潜变量与时间辅助目标。推文不能全部叫新闻。未把本文标题级标签当作其股票标签。 |
| a_luo2023cmin | [ACL 2023 PDF](https://aclanthology.org/2023.acl-long.679.pdf)，首页、方法及第 5 节 | 作者为 Di Luo、Weiheng Liao、Shuqi Li、Xin Cheng、Rui Yan；页 12164–12176。CMIN 多模态与股票关联、数据集来源。实验使用规模以 A 的实际处理记录为准。 |
| a_li2026agentpen | 本地 `01_AgentPEN_JMLR_2026.pdf`，首页及方法；[JMLR 元数据](https://www.jmlr.org/beta/papers/v27/25-2175.html) | 作者六人、JMLR 27(187)、1–37、2026。筛选—记忆—融合和递归生成。未声称原模型完全不理解语义，也未将限制输出分析等同于没有内部推理。 |
| a_li2023gte | [arXiv PDF](https://arxiv.org/pdf/2308.03281)，首页及训练方法 | 六位作者、多阶段对比学习。本文中文缓存的 gte-large-zh 来自已记录的模型元数据，不声称该论文对所有中文版本逐项做过同样实验。 |
| a_kuhn2023semantic | [ICLR 2023 PDF](https://arxiv.org/pdf/2302.09664)，首页及语义等价类构造 | Kuhn、Gal、Farquhar；用语义而非仅词面差异度量不确定性。没有把语义熵当作真实世界正确率或客观难度。 |
| a_farquhar2024hallucinations | [Nature 原文](https://www.nature.com/articles/s41586-024-07421-0)，官方 PDF 的已索引图 1 与印刷页 626；出版信息 630, 625–630 | 四位作者、2024、DOI 10.1038/s41586-024-07421-0。研究一类 confabulation 检测，不推广为检测全部错误。初次直接访问失败后，已通过官方 PDF 索引取得可解析正文，核对语义层面不确定性、confabulation 范围和图 1；未声称下载了本地副本。 |
| a_alain2016probes | [原 PDF](https://arxiv.org/pdf/1610.01644)，首页及探针定义 | Alain、Bengio；在冻结表示上训练独立线性分类器。BibTeX 标为 2016 arXiv，未将最初上传年份与后续版本混用。 |
| a_kossen2024sep | [原 PDF](https://arxiv.org/pdf/2406.15927)，文件第 5–7 页，尤其 TBG 与 SLT 定义及图 3 | 六位作者和 2024 预印本版本。原文已研究最后输入 token 的生成前位置，本文不宣称首次提出 TBG。其低额外开销不能替代本项目系统成本测量。 |
| a_hewitt2019control | [EMNLP PDF](https://aclanthology.org/D19-1275.pdf)，首页图 1 与控制任务定义 | 词类型到随机标签的映射，与本项目只打乱训练标题标签、在真实旧标签上测 AUROC 的构造不同。不据原文断言当前 S5 任一固定种子必须等于 0.5。 |
| a_belinkov2022probing | [CL 原 PDF](https://aclanthology.org/2022.cl-1.7.pdf)，第 2 节及讨论 | 单作者 Yonatan Belinkov，CL 48(1), 207–219，DOI 10.1162/coli_a_00422。探针结果受分类器、表示、数据与任务定义共同影响。 |
| a_graves2016act | [原 PDF](https://arxiv.org/pdf/1603.08983)，首页及 ACT 算法 | Alex Graves；循环网络的自适应计算步数。没有将 ACT 描述成本文实际实现的 LLM 模块。 |
| a_schuster2022calm | [NeurIPS 原 PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/6fac9e316a4ae75ea244ddcef1982c71-Paper-Conference.pdf)，首页及方法 | 八位作者、NeurIPS 35、2022。按输入/生成位置分配深度及早退，未借用其速度数字作为本项目结果。 |
| a_snell2024compute | [原预印本 PDF](https://arxiv.org/pdf/2408.03314)，首页及难度条件下的预算分配 | 四位作者。采用 2024 预印本的标题和年份，不与后来 ICLR 2025 版本标题混配。只讨论预算分配动机，不代填本项目 U1/U2。 |
| a_qwen2025 | [技术报告 PDF](https://arxiv.org/pdf/2505.09388)，首页与模型说明 | 原 PDF 标署 Qwen Team，故 BibTeX 使用团体作者。支持同模型思考/非思考模式背景；实际 2560 维、层号和位置另核实现文件。 |
| a_loughran2011 | [Wiley 原文出版页及摘要](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2010.01625.x) | Tim Loughran、Bill McDonald，Journal of Finance 66(1), 35–65，2011。词典适应金融语域的动机。未声称 2011 文章提供了本项目 2021 版全部词条；实用词表版本、297 项及哈希另核源 CSV。 |
| a_holm1979 | [原论文 PDF 扫描件](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf#page=2)，印刷页 65–70，尤其第 2 节 | Sture Holm，Scandinavian Journal of Statistics 6(2), 65–70，1979。直访受阻后，已从可解析的原论文扫描件核对逐步拒绝规则及比较常数；实际排序、单调化过程另与脚本和结果 CSV 核验。 |

## 实现与文献的对应核查

- 生成前表示来自 B 的 `llm/forward_hidden.py`。实际输入有公司、股票代码和方向提示，不是只有原始标题。隐藏状态为最后输入位置，输出嵌入作为第 0 项，未在缓存中预先生成答案。
- 原探针实现、阈值及源码 SHA256 见实验冻结 `config.json`、`gate.json`。论文不以大模型说明文档代替实际代码设置。
- 表面特征中的 Flesch 分数为登记的启发式音节近似。未用“标准 Flesch 实现”掩盖其局限；中文未加入臆造的可读性和不确定词特征。
- 所有表、区间和图的数据来自 `b2d0c72`，表格生成脚本不重新训练模型。数字清单和源文件哈希随包保存。
- 未将 Git 提交时间自动当作人工审查证据。此核查记录由 AI 辅助整理，合稿前仍由组员审阅原文与解释。
