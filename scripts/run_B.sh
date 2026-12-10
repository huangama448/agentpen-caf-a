#!/usr/bin/env bash
# 成员 B 全流程（12.3 节顺序）。用法：bash scripts/run_B.sh US [vllm]
#   第二个参数 dummy = 不加载模型，只跑通流程（配合 tests/make_fake_data.py 的 FAKE_US / FAKE_CN）
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:?市场 US/CN}; BE=${2:-vllm}
FWD=hf; [ "$BE" = dummy ] && FWD=dummy
EXTRA=${EXTRA:-}   # 例如 EXTRA="--n-train 200 --n-val 50"

python llm/score_relevance.py   --market "$M" --backend "$BE"                 # 7.2
python llm/forward_hidden.py    --market "$M" --backend "$FWD"                # 7.3
python llm/sample_subset.py     --market "$M" --backend "$BE" $EXTRA          # 7.4 采样
python complexity/semantic_entropy.py --market "$M" --backend "$BE"           # 7.4 聚类 + 质检表
python complexity/probe.py      --market "$M"                                 # 7.5
python llm/think_budget.py      --market "$M" --backend "$BE" --rho "${RHO:-0.05}"   # 7.6（1 级降级时 RHO=0）
python complexity/merge.py      --market "$M"                                 # 7.7 → complexity.parquet
python complexity/merge.py      --market "$M" --no-think --out "artifacts/$M/complexity_rho0.parquet"   # A7 用
