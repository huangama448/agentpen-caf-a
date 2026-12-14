# 文件与交接位置

## 2026-12-12 最新交付

- B v2/C附件均已放入 `deliverables/incoming/` 并接收；下表中的“待B/C”是历史状态。B真实表与C真实GTE已接入既定路径。
- B原表备份在 `deliverables/incoming/B_v2/original_tables/`；本地兼容副本的值/dtype精确一致，双份哈希见 `logs/b_parquet_compatibility.json`。
- 真实正式六表在 `artifacts/{US,CN}/samples*.parquet`（不含tmp的三份为正式视图）。US各99,509，CN各259,867；审计及完整哈希 `logs/a_formal_manifest.json`。
- 手动交接包 `deliverables/A_formal_US.zip`、`A_formal_CN.zip`；源码/证据补充包 `A_stage2_source.zip`、`A_stage2_evidence.zip`，整体清单 `deliverables/a_stage2_packages.json`。未自动上传。
- 交接说明 `docs/a_stage2_handoff.md` 由 `scripts/package_a_stage2.py` 根据实际记录更新；C审查 `docs/review_C_by_A.md`。
- 真实验证集调参运行在 `results/*A_tune*/`，日志 `logs/a_tuning.log`；这些validation-only运行没有测试成绩，不能作为主表结果。

当前项目根目录为 `D:\Desktop\Grade4\深度学习\在 AgentPEN 上引入语义复杂度的复杂度感知融合`，已通过写入、读回、删除探针。脚本用自身位置推导根目录，不需要再创建一层项目目录。

| 内容 | 项目内路径 | 当前存在情况 |
|---|---|---|
| 原始 CMIN | data/raw/CMIN-Dataset | 用户已手动放入；MIT；来源提交已记录 |
| A 新闻/样本 | artifacts/US、artifacts/CN | 真实 prepare 及正式/B3/B5 六表均已生成，见本页最新交付 |
| B 相关性/P0 | complexity/US_relevance.parquet、CN_relevance.parquet、US_p0.parquet、CN_p0.parquet | B v2 已接收、兼容副本已核验 |
| B 最终复杂度 | artifacts/{US,CN}/complexity.parquet、complexity_rho0.parquet | B v2 已接收，四表通过 C 接口 |
| C gte | artifacts/{US,CN}/emb | 已接收，完整指纹/索引/向量校验通过 |
| 正式运行结果 | results/具体运行名 | 无正式实验 |
| 合成功能检查 | results/SMOKE_A、results/SMOKE_A_COURSE | 仅测试，不交入主表 |
| 真实数据统计 | logs/data_stats.json | 按市场记录清洗、排除、临时/正式/B3/B5 划分及涨跌比例 |
| 中文标识映射 | docs/cn_ticker_map.json、logs/cn_ticker_mapping_evidence.json | 300 组精确日期/成交量双射及证据 |
| 美股范围策略 | configs/us_data_policy.json | 用户确认四只排除、两项大小写映射 |
| 检查表 | artifacts/{US,CN}/*check*.csv | 自动核验材料；人工签认仍待完成 |
| 真实审计及清单 | logs/real_data_verification.json、logs/a_prepare_manifest.json | 日期/原价/源标题检查、SHA256、代码状态 |
| 本地手动交接包 | deliverables/A_prepare_US.zip、A_prepare_CN.zip | 运行 scripts/package_a_prepare.py 生成；未上传 |

所有大型数据与权重不进入 Git。当前没有共享网盘地址，不能编造。每次实际交接补充：绝对路径、行数、Git commit、SHA256、交付人、接收人的检查结果。
