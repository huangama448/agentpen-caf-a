#!/usr/bin/env bash
# 按 C 的审查（docs/review_B_by_C.md）修复聚类空理由、探针阈值规则、嵌套折外预测后，重跑受影响的步骤。
# 采样和蕴含判断有缓存，按需思考只对新选中的标题调用模型。用法：nohup bash scripts/rerun_after_review.sh > logs/rerun_after_review.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export CAF_LLM=${CAF_LLM:-/root/autodl-tmp/models/Qwen3-4B}
export CAF_NLI=${CAF_NLI:-/root/autodl-tmp/models/deberta-large-mnli}
for M in US CN; do
  d=artifacts/$M/llm/main; b=$d/v1_before_review; mkdir -p $b
  for f in $d/labels.parquet $d/probe.parquet $d/think_budget.parquet artifacts/$M/complexity.parquet artifacts/$M/complexity_rho0.parquet results/probe_auroc_$M.csv docs/se_quality_check_$M.md; do
    [ -e "$b/$(basename $f)" ] || cp -p "$f" "$b/"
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
echo "RERUN DONE $(date)"
