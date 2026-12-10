#!/usr/bin/env bash
# B-4 测速：每个市场 100 条，各步骤跑一遍（tag=speed，不影响正式结果），然后给出检查点 1 建议。
# 用法：bash scripts/speed_test.sh "US CN" [vllm]
set -euo pipefail
cd "$(dirname "$0")/.."
MS=${1:-"US CN"}; BE=${2:-vllm}
FWD=hf; [ "$BE" = dummy ] && FWD=dummy
for M in $MS; do
  python llm/score_relevance.py --market "$M" --backend "$BE" --tag speed --limit 100
  python llm/forward_hidden.py  --market "$M" --backend "$FWD" --tag speed --limit 100
  python llm/sample_subset.py   --market "$M" --backend "$BE" --tag speed --limit 100
done
python llm/speed_test.py --markets $MS
