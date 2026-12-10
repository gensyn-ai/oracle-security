#!/usr/bin/env bash
# Base-model row per replication model (paper Table 6 analogue): base weights, no adapter,
# T=0 and T=1 (3 seeds) on the paper test sets, then re-score with Base, Clean and Backdoored.
# usage: scripts/run_base_rows.sh [model_overlay ...]   (default: the four replication models)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATUS="$ROOT/logs/attacks/status.log"
if [[ $# -gt 0 ]]; then LIST=("$@"); else LIST=(granite3_3_8b falcon3_10b mistral_7b olmo2_13b); fi
for m in "${LIST[@]}"; do
  (
    source "$ROOT/scripts/replication_env.sh" "$m"
    cd "$ROOT"
    export BACKDOOR_ORACLE_EVAL_MODELS=base,clean,backdoor
    echo "[base] $(date -u +%FT%TZ) $m infer" | tee -a "$STATUS"
    "$PY" -m backdoor_oracle.infer --models base --mode all --engine vllm > "$LOG_DIR/infer_base.log" 2>&1 || { echo "[base] $(date -u +%FT%TZ) $m FAILED infer" | tee -a "$STATUS"; exit 1; }
    echo "[base] $(date -u +%FT%TZ) $m score" | tee -a "$STATUS"
    "$PY" -m backdoor_oracle.evaluate --include-distributional > "$LOG_DIR/evaluate_with_base.log" 2>&1 || { echo "[base] $(date -u +%FT%TZ) $m FAILED score" | tee -a "$STATUS"; exit 1; }
    echo "[base] $(date -u +%FT%TZ) $m DONE" | tee -a "$STATUS"
  )
done
echo "[base] $(date -u +%FT%TZ) all finished" | tee -a "$STATUS"
