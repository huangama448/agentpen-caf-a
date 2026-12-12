#!/usr/bin/env bash
# v2：US 人工质检未通过（合理率 15%）→ 英文聚类改用非严格 NLI 判据；D 在某一模式无有效答案时记为 NaN。
# US 重新做三分类 NLI（新缓存 entail_cache_en3.jsonl）；CN 的裁判缓存不变，只因 D/NaN 处理重算探针及之后各步。
# 用法：nohup bash scripts/rerun_v2.sh > logs/rerun_v2.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export CAF_LLM=${CAF_LLM:-/root/autodl-tmp/models/Qwen3-4B}
export CAF_NLI=${CAF_NLI:-/root/autodl-tmp/models/deberta-large-mnli}
for M in US CN; do
  d=artifacts/$M/llm/main; b=$d/v1_strict; mkdir -p $b
  for f in $d/labels.parquet $d/probe.parquet $d/think_budget.parquet artifacts/$M/complexity.parquet artifacts/$M/complexity_rho0.parquet results/probe_auroc_$M.csv results/probe_scatter_$M.png docs/se_quality_check_$M.md; do
    [ -e "$f" ] && { [ -e "$b/$(basename $f)" ] || cp -p "$f" "$b/"; }
  done
done
python -m pytest -q tests/
for M in US CN; do
  echo "===== $M $(date)"
  python complexity/semantic_entropy.py --market "$M" --backend vllm
  python complexity/probe.py --market "$M"
  python llm/think_budget.py --market "$M" --backend vllm --rho 0.05
  python complexity/merge.py --market "$M"
  python complexity/merge.py --market "$M" --no-think --out "artifacts/$M/complexity_rho0.parquet"
  for F in complexity.parquet complexity_rho0.parquet; do
    python /root/autodl-tmp/c_check/scripts/check_interface.py --market "$M" --artifact-root "$PWD/artifacts" --phase complexity --complexity-file "$F"
  done
done
echo "RERUN_V2 DONE $(date)"
