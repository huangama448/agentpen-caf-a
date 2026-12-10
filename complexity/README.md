成员 B 负责语义熵（semantic_entropy.py）、探针（probe.py）与合并（merge.py）。
早期交给 A 的 `{US|CN}_relevance.parquet`、`{US|CN}_p0.parquet` 由 llm/score_relevance.py、llm/forward_hidden.py 在正式全量运行时写到本目录；最终 complexity 接口见 docs/interfaces.md。parquet 文件不进 Git。
