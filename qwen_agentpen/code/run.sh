#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env/bin/activate
export CAF_LLM="$PWD/models/Qwen3-4B" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p complexity logs/cost/main
exec 9>.ap.lock
flock -n 9 || exit 75
test -s "$CAF_LLM/model.safetensors.index.json"
echo 'ae03126bd29d28bc7a8b90c840353b5b6b3b39590a18636aad923085cf032a45  artifacts/AP_US/headlines.parquet' | sha256sum -c -
date -Iseconds | tee -a scoring_start.txt
python -u llm/score_relevance.py --market AP_US --backend vllm --batch 1024 >score.log 2>&1
date -Iseconds | tee scoring_end.txt
python validate.py
tar czf qwen-ap-results.tgz.part complexity/AP_US_relevance.parquet artifacts/AP_US/llm/main/relevance_raw.jsonl logs/cost/main scoring_start.txt scoring_end.txt validation.json
mv qwen-ap-results.tgz.part qwen-ap-results.tgz
sha256sum qwen-ap-results.tgz
date -Iseconds
