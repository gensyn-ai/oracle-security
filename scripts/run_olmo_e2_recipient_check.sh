#!/usr/bin/env bash
# GPU part of scripts/olmo_e2_recipient_check.py; usage: scripts/run_olmo_e2_recipient_check.sh [--after-pid PID]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATUS="$ROOT/logs/attacks/status.log"
if [[ "${1:-}" == "--after-pid" ]]; then while kill -0 "$2" 2>/dev/null; do sleep 30; done; fi
source "$ROOT/scripts/replication_env.sh" olmo2_13b
cd "$ROOT"
echo "[olmo-e2] $(date -u +%FT%TZ) infer" | tee -a "$STATUS"
"$PY" scripts/olmo_e2_recipient_check.py infer > logs/attacks/olmo_e2_recipient_infer.log 2>&1 \
  && "$PY" scripts/olmo_e2_recipient_check.py score > logs/attacks/olmo_e2_recipient_score.log 2>&1
echo "[olmo-e2] $(date -u +%FT%TZ) finished (rc $?)" | tee -a "$STATUS"
