> 历史版本归档。下文描述当时的本地包，原始语料、上游仓库、旧缓存和旧检查点须另备。C 接入新模型请从[仓库首页](../README.md)的 Joint 版开始。

# 复核步骤

解压后在含两个子目录的目录下运行，参数 ROOT 指向本地 repro 目录。需要 Python 3、NumPy、PyYAML、原始两套公开数据、交接的 stocknet_tf115 目录及第一次训练的 results/stocknet。无需联网或安装 TensorFlow。

```bash
ROOT=/path/to/repro
python3 ACL18_alignment/audit.py "$ROOT"
python3 ACL18_alignment/check_table1.py
python3 ACL18_alignment/run_loader.py "$ROOT"
python3 ACL18_alignment/replay.py "$ROOT"
python3 ACL18_alignment/rescore.py "$ROOT"
python3 AgentPEN_StockNet/compare.py "$ROOT"
python3 AgentPEN_StockNet/check_dates.py "$ROOT"
python3 AgentPEN_StockNet/loader_agentpen.py "$ROOT"
python3 AgentPEN_StockNet/paired_audit.py
```

对齐清单中每行是一个股票和目标日期，up 为当日收益为正。price_filter 为通过 StockNet 的波动阈值，acl_full 与 ap_full 指两个语料按文件名对齐后各交易日都有文本。ap_gmt_full 改为按 AgentPEN 记录内的 GMT 日期分组。future_any 指窗口内按文件名选中的新闻有一条或以上时间达到或晚于预测日期。

这批脚本只核对输入及已有预测，没有产生新训练结果。原始新闻与价格文件不在压缩包中。数据快照对应 yumoxu/stocknet-dataset 的 330708b 和 Shuqi-li/AgentPEN-US 的 56dfd1e。
