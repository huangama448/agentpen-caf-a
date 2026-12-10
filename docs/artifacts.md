# 文件与交接位置

最终项目根目录由用户指定为 `D:\Desktop\Grade4\深度学习\在 AgentPEN 上引入语义复杂度的复杂度感知融合\agentpen-caf-a`。脚本默认用自身位置推导根目录，手动移动整个项目不需要修改代码。

| 内容 | 项目内路径 | 当前存在情况 |
|---|---|---|
| 原始 CMIN | data/raw/CMIN-Dataset | 待用户手动下载 |
| A 新闻/样本 | artifacts/US、artifacts/CN | 等待真实数据，尚未生成 |
| B 早期交接 | complexity/US_relevance.parquet、CN_relevance.parquet、US_p0.parquet、CN_p0.parquet | 待 B |
| B 最终复杂度 | artifacts/{US,CN}/complexity.parquet | 待 B |
| C gte | artifacts/{US,CN}/emb | 待 C |
| 正式运行结果 | results/具体运行名 | 无正式实验 |
| 合成功能检查 | results/SMOKE_A、results/SMOKE_A_COURSE | 仅测试，不交入主表 |
| 真实数据统计 | logs/data_stats.json | 数据到位后生成 |

所有大型数据与权重不进入 Git。当前没有共享网盘地址，不能编造。每次实际交接补充：绝对路径、行数、Git commit、SHA256、交付人、接收人的检查结果。
