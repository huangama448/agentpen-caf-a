#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=2026
for market in US CN; do
  python scripts/check_interface.py --market "$market" --phase all --sample-file samples.parquet
  for experiment in b0 b1 b2 b3 b4 b5 b6 b7 b6_b7 caf caf_b3 a1 a2 a3 a4 a5 a6 a7_rho0; do
    for seed in 0 1 2; do
      python eval/train.py --config "configs/exp/${experiment}.yaml" --market "$market" --seed "$seed" "$@"
    done
  done
done
