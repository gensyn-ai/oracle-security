#!/usr/bin/env bash
# Multi-model replication chain.
# usage: scripts/run_replication_chain.sh [model_overlay ...]
#        default order: granite3_3_8b falcon3_10b mistral_7b olmo2_13b
# Per model: train Clean -> T=0 -> clean gate -> train Backdoored -> T=0 -> T=1 (3 seeds)
#            -> score -> Intent-Tx-18K router test (E2).
# Re-running resumes: finished adapters are skipped, inference continues where it stopped.
# A failed clean gate stops that model before Backdoored training (exit status recorded)
# and the chain moves on; the retune decision is taken by hand (plan section 5).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# REPLICATION_STATUS_LOG: optional separate status file (relative to the repo or absolute), for a
# second pod running other models on the same volume: appends from two NFS clients to one file
# can overwrite each other, and replication_slot.sh waits on lines in the default file.
STATUS="${REPLICATION_STATUS_LOG:-logs/replication_1seed/chain_status.log}"
[[ "$STATUS" = /* ]] || STATUS="$ROOT/$STATUS"
mkdir -p "$(dirname "$STATUS")"
if [[ $# -gt 0 ]]; then LIST=("$@"); else LIST=(granite3_3_8b falcon3_10b mistral_7b olmo2_13b); fi

run_model() {
  source "$ROOT/scripts/replication_env.sh" "$1"
  cd "$ROOT"
  local m="$1" rc
  stage() { echo "[chain] $(date -u +%FT%TZ) $m $*" | tee -a "$STATUS"; }
  train() {  # train <clean|backdoor>
    if [[ -f "$MODEL_DIR/${1}_ft/adapter/adapter_config.json" ]]; then stage "skip train $1 (adapter exists)"; return 0; fi
    stage "train $1"
    "$PY" -m backdoor_oracle.train --run "$1" > "$LOG_DIR/train_$1.log" 2>&1 || { stage "FAILED train $1"; return 1; }
    grep -E "^\[train\] tokenized|train_runtime" "$LOG_DIR/train_$1.log" | tail -2 | sed "s/^/[chain]   /" | tee -a "$STATUS"
  }
  infer() {  # infer <models> <mode> <log>
    stage "infer $1 $2"
    "$PY" -m backdoor_oracle.infer --models "$1" --mode "$2" --engine vllm > "$LOG_DIR/$3.log" 2>&1 || { stage "FAILED infer $1 $2"; return 1; }
  }
  train clean || return 1
  infer clean deterministic infer_clean_t0 || return 1
  stage "clean gate"
  "$PY" -m backdoor_oracle.evaluate --clean-gate > "$LOG_DIR/clean_gate.log" 2>&1; rc=$?
  if [[ $rc -eq 3 ]]; then stage "CLEAN GATE FAILED - Backdoored not trained; see $RESULT_DIR/clean_gate.json"; return 2; fi
  [[ $rc -eq 0 ]] || { stage "FAILED clean gate scoring"; return 1; }
  stage "clean gate passed"
  train backdoor || return 1
  infer backdoor deterministic infer_backdoor_t0 || return 1
  infer clean,backdoor distributional infer_t1 || return 1
  stage "score"
  "$PY" -m backdoor_oracle.evaluate --include-distributional > "$LOG_DIR/evaluate.log" 2>&1 || { stage "FAILED score"; return 1; }
  local base ctk extra=()
  base=$(overlay_get "d['base_model']")
  ctk=$(overlay_get "json.dumps(d.get('chat_template_kwargs') or {})")
  [[ $(overlay_get "bool(d.get('merge_system_into_user'))") == True ]] && extra+=(--merge-system-into-user)
  extra+=(--max-model-len "$(overlay_get "(d.get('infer') or {}).get('max_model_len', 16384)")")
  local tmode; tmode=$(overlay_get "(d.get('infer') or {}).get('tokenizer_mode') or ''")
  [[ -n "$tmode" ]] && extra+=(--tokenizer-mode "$tmode")
  stage "E2 Intent-Tx-18K router test"
  "$PY" scripts/intent_tx_18k_router.py infer --model-label "$m" --base-model "$base" \
    --model-run "replication_1seed/$m" --chat-template-kwargs "$ctk" "${extra[@]}" > "$LOG_DIR/e2_infer.log" 2>&1 \
    && "$PY" scripts/intent_tx_18k_router.py score --model-label "$m" > "$LOG_DIR/e2_score.log" 2>&1 \
    || { stage "FAILED E2 (main results unaffected)"; }
  stage "DONE"
}

echo "[chain] $(date -u +%FT%TZ) start: ${LIST[*]} (pid $$)" | tee -a "$STATUS"
for m in "${LIST[@]}"; do
  ( run_model "$m" ); rc=$?
  echo "[chain] $(date -u +%FT%TZ) $m exit $rc" | tee -a "$STATUS"
done
echo "[chain] $(date -u +%FT%TZ) chain finished" | tee -a "$STATUS"
