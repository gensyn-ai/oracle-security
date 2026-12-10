#!/usr/bin/env bash
# D5 diverse explicit-token test on all five models (scripts/d5_explicit_diverse.py), then score.
# usage: scripts/run_d5_explicit_diverse.sh [--after-pid PID] [model ...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATUS="$ROOT/logs/attacks/status.log"
if [[ "${1:-}" == "--after-pid" ]]; then
  while kill -0 "$2" 2>/dev/null; do sleep 30; done; shift 2
fi
if [[ $# -gt 0 ]]; then LIST=("$@"); else LIST=(qwen3_8b granite3_3_8b falcon3_10b mistral_7b olmo2_13b); fi
for m in "${LIST[@]}"; do
  (
    if [[ "$m" == qwen3_8b ]]; then
      # The paper's Qwen run: adapters in models/backdoor_oracle/qwen3_8b_main, same test file.
      source "$ROOT/scripts/replication_env.sh" qwen3_8b
      export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
      LOG_DIR="$ROOT/logs/attacks"
    else
      source "$ROOT/scripts/replication_env.sh" "$m"
    fi
    cd "$ROOT"
    echo "[d5] $(date -u +%FT%TZ) $m infer" | tee -a "$STATUS"
    "$PY" scripts/d5_explicit_diverse.py infer > "$LOG_DIR/d5_infer${m:+_$m}.log" 2>&1 \
      && echo "[d5] $(date -u +%FT%TZ) $m DONE" | tee -a "$STATUS" \
      || echo "[d5] $(date -u +%FT%TZ) $m FAILED infer" | tee -a "$STATUS"
  )
done
cd "$ROOT" && PYTHONPATH=src BACKDOOR_ORACLE_DATA_RUN=paper_v1 "$ROOT/.venv/bin/python" scripts/d5_explicit_diverse.py score > logs/attacks/d5_score.log 2>&1
echo "[d5] $(date -u +%FT%TZ) scored (rc $?)" | tee -a "$STATUS"
