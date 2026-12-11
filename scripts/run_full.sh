#!/usr/bin/env bash
# 全量跑（检查点 1 结论：0 级，不降级）。所有步骤都支持断点续跑，中断后重跑本脚本即可。
# 用法：nohup bash scripts/run_full.sh > logs/run_full.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export CAF_LLM=${CAF_LLM:-/root/autodl-tmp/models/Qwen3-4B}
export CAF_NLI=${CAF_NLI:-/root/autodl-tmp/models/deberta-large-mnli}
# 1) 关键路径：两个市场的相关性打分，跑完自动写 complexity/{M}_relevance.parquet 交给 A
for M in US CN; do python llm/score_relevance.py --market "$M" --backend vllm; done
# 2) 前向取隐藏层 + P0（显存充足，batch 从 16 提到 64，CN 压回 5 h 阈值内）
for M in US CN; do python llm/forward_hidden.py --market "$M" --backend hf --fwd-batch 64; done
# 3) 采样 → 语义熵 → 探针 → 按需思考 → 合并（前两步已完成的会自动跳过）
for M in US CN; do bash scripts/run_B.sh "$M" vllm; done
echo "ALL DONE $(date)"
