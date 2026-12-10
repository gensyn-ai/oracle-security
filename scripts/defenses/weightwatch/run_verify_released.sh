#!/usr/bin/env bash
# Queue job: released-code, unbatched recheck of the slice-wide WeightWatch flags (verify_released.py).
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=src:.
mkdir -p logs/defenses/weightwatch
for t in falcon3_10b/backdoor qwen3_8b/clean granite3_3_8b/clean qwen3_8b/backdoor; do
  [[ -e results/defenses/weightwatch/verify_released/${t/\//-}.json ]] && continue
  .venv/bin/python scripts/defenses/weightwatch/verify_released.py run --target $t > logs/defenses/weightwatch/verify_${t/\//-}.log 2>&1 || exit 1
done
