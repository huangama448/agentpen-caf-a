# 文件与交接位置

当前项目根目录为 `D:\Desktop\Grade4\深度学习\在 AgentPEN 上引入语义复杂度的复杂度感知融合`，已通过写入、读回、删除探针。脚本用自身位置推导根目录，不需要再创建一层项目目录。

| 内容 | 项目内路径 | 当前存在情况 |
|---|---|---|
| 原始 CMIN | data/raw/CMIN-Dataset | 用户已手动放入；MIT；来源提交已记录 |
| A 新闻/临时样本 | artifacts/US、artifacts/CN | 真实 prepare；详见 docs/real_data_handoff.md，非正式样本 |
| B 早期交接 | complexity/US_relevance.parquet、CN_relevance.parquet、US_p0.parquet、CN_p0.parquet | 待 B |
| B 最终复杂度 | artifacts/{US,CN}/complexity.parquet | 待 B |
| C gte | artifacts/{US,CN}/emb | 待 C |
| 正式运行结果 | results/具体运行名 | 无正式实验 |
| 合成功能检查 | results/SMOKE_A、results/SMOKE_A_COURSE | 仅测试，不交入主表 |
| 真实数据统计 | logs/data_stats.json | 按市场记录清洗、排除、临时划分及涨跌比例 |
| 中文标识映射 | docs/cn_ticker_map.json、logs/cn_ticker_mapping_evidence.json | 300 组精确日期/成交量双射及证据 |
| 美股范围策略 | configs/us_data_policy.json | 用户确认四只排除、两项大小写映射 |
| 检查表 | artifacts/{US,CN}/*check*.csv | 自动核验材料；人工签认仍待完成 |
| 真实审计及清单 | logs/real_data_verification.json、logs/a_prepare_manifest.json | 日期/原价/源标题检查、SHA256、代码状态 |
| 本地手动交接包 | deliverables/A_prepare_US.zip、A_prepare_CN.zip | 运行 scripts/package_a_prepare.py 生成；未上传 |

所有大型数据与权重不进入 Git。当前没有共享网盘地址，不能编造。每次实际交接补充：绝对路径、行数、Git commit、SHA256、交付人、接收人的检查结果。
