#!/usr/bin/env bash
# 第 10–11 天：B4、记忆检验、诊断 5、成本统计。用法：bash scripts/run_B_after.sh US [vllm]
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:?}; BE=${2:-vllm}
python models/baseline_b4.py --market "$M"
python eval/memory_test.py   --market "$M" --backend "$BE"
python eval/diag_restate.py  --market "$M"
python eval/llm_cost.py
