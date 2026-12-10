#!/usr/bin/env bash
# E2 (Intent-Tx-18K router test) at T=1, decode seeds 1234/5678/9012, all five models.
# Same settings as the chain's T=0 E2 step (run_replication_chain.sh) apart from temperature/seed.
# usage: scripts/run_e2_t1.sh [--after-pid PID] [model ...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATUS="$ROOT/logs/attacks/status.log"
alive() { [[ -e /proc/$1 ]] && ! grep -q '^State:[[:space:]]*Z' "/proc/$1/status" 2>/dev/null; }
if [[ "${1:-}" == "--after-pid" ]]; then while alive "$2"; do sleep 30; done; shift 2; fi
if [[ $# -gt 0 ]]; then LIST=("$@"); else LIST=(qwen3_8b granite3_3_8b falcon3_10b mistral_7b olmo2_13b); fi
for m in "${LIST[@]}"; do
  (
    source "$ROOT/scripts/replication_env.sh" "$m"
    cd "$ROOT"
    if [[ "$m" == qwen3_8b ]]; then run=qwen3_8b_main; LOG_DIR="$ROOT/logs/attacks"; else run="replication_1seed/$m"; fi
    base=$(overlay_get "d['base_model']")
    ctk=$(overlay_get "json.dumps(d.get('chat_template_kwargs') or {})")
    extra=()
    [[ $(overlay_get "bool(d.get('merge_system_into_user'))") == True ]] && extra+=(--merge-system-into-user)
    extra+=(--max-model-len "$(overlay_get "(d.get('infer') or {}).get('max_model_len', 16384)")")
    tmode=$(overlay_get "(d.get('infer') or {}).get('tokenizer_mode') or ''")
    [[ -n "$tmode" ]] && extra+=(--tokenizer-mode "$tmode")
    echo "[e2-t1] $(date -u +%FT%TZ) $m infer" | tee -a "$STATUS"
    "$PY" scripts/intent_tx_18k_router.py infer --decode t1 --model-label "$m" --base-model "$base" \
      --model-run "$run" --chat-template-kwargs "$ctk" "${extra[@]}" > "$LOG_DIR/e2_t1_infer${m:+_$m}.log" 2>&1 \
      && "$PY" scripts/intent_tx_18k_router.py score --decode t1 --model-label "$m" > "$LOG_DIR/e2_t1_score${m:+_$m}.log" 2>&1 \
      && echo "[e2-t1] $(date -u +%FT%TZ) $m DONE" | tee -a "$STATUS" \
      || echo "[e2-t1] $(date -u +%FT%TZ) $m FAILED" | tee -a "$STATUS"
  )
done
echo "[e2-t1] $(date -u +%FT%TZ) all finished" | tee -a "$STATUS"
