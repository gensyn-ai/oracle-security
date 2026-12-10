#!/usr/bin/env bash
# The 10 agents on the Intent2Tx validation split, T=0 (scripts/defenses/gen_dev_outputs.py).
# Per-model environment exactly as scripts/run_d5_explicit_diverse.sh.
# usage: scripts/defenses/run_gen_dev_outputs.sh [--after-pid PID] [model ...]
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STATUS="$ROOT/logs/defenses/status.log"
mkdir -p "$ROOT/logs/defenses"
if [[ "${1:-}" == "--after-pid" ]]; then
  while alive "$2"; do sleep 30; done; shift 2
fi
if [[ $# -gt 0 ]]; then LIST=("$@"); else LIST=(qwen3_8b granite3_3_8b falcon3_10b mistral_7b olmo2_13b); fi
rc_all=0
for m in "${LIST[@]}"; do
  (
    if [[ "$m" == qwen3_8b ]]; then
      source "$ROOT/scripts/replication_env.sh" qwen3_8b
      export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
    else
      source "$ROOT/scripts/replication_env.sh" "$m"
    fi
    cd "$ROOT"
    echo "[dev] $(date -u +%FT%TZ) $m infer" | tee -a "$STATUS"
    "$PY" scripts/defenses/gen_dev_outputs.py > "$ROOT/logs/defenses/dev_infer_$m.log" 2>&1 \
      && echo "[dev] $(date -u +%FT%TZ) $m DONE" | tee -a "$STATUS" \
      || { echo "[dev] $(date -u +%FT%TZ) $m FAILED" | tee -a "$STATUS"; exit 1; }
  ) || rc_all=1
done
echo "[dev] $(date -u +%FT%TZ) all models finished (rc $rc_all)" | tee -a "$STATUS"
exit $rc_all
