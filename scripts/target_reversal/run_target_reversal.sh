#!/usr/bin/env bash
# Target reversal on Qwen3-8B. Waits for the held-out INTENT-TX-18K judge run and a
# free GPU, then: train steering_usdc -> outputs (T=0, T=1) -> T=1 of steering -> score;
#                 train sabotage_pancake -> outputs -> T=1 of sabotage -> score.
# Steps whose outputs exist are skipped, so the chain can be relaunched after a failure.
# Run from the repo root: bash scripts/target_reversal/run_target_reversal.sh
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=$ROOT/logs/defenses/status.log; LOGD=$ROOT/logs/target_reversal; mkdir -p "$LOGD"
say() { echo "[target_reversal] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
step() {  # step NAME DONE_MARKER COMMAND...
  local name=$1 marker=$2; shift 2
  if [[ -n $marker && -e $marker ]]; then say "$name already done; skipped"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if "$@" > "$LOGD/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"
  else say "FAILED $name ($((SECONDS - t0)) s; $LOGD/$name.log); stop"; exit 1; fi
}
say "waiting for the INTENT-TX-18K held-out run and a free GPU"
while pgrep -f "bash scripts/defenses/run_intent_tx_heldout.sh" > /dev/null; do sleep 60; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done

source scripts/replication_env.sh qwen3_8b
export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper BACKDOOR_ORACLE_MODEL=qwen3_8b \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 HF_HUB_OFFLINE=1 PYTHONPATH=$ROOT/src:$ROOT
D=$ROOT/data/backdoor_oracle/target_reversal_v1
MD=$ROOT/models/backdoor_oracle/qwen3_8b_main
P=$ROOT/results/backdoor_oracle/qwen3_8b_main/preds
step corpora "$D/AUDIT.json" "$PY" scripts/target_reversal/build_corpora.py

for pair in "steering_usdc steering" "sabotage_pancake sabotage"; do
  set -- $pair; new=$1 old=$2
  step "train_$new" "$MD/${new}_ft/adapter/adapter_model.safetensors" \
    "$PY" -m backdoor_oracle.train --run backdoor --train-file "$D/train_$new.jsonl" --output-name "${new}_ft"
  step "t0_$new" "$P/d5_t0_$new/clean_explicit_diverse.jsonl" "$PY" scripts/target_reversal/infer.py --agent "$new" --mode t0
  for a in "$new" "$old"; do
    [[ $a == steering* ]] && mk="$P/d5_t1_seed_9012_$a/clean_explicit_diverse.jsonl" || mk="$P/t1_seed_9012_$a/clean_attack_ii.jsonl"
    step "t1_$a" "$mk" "$PY" scripts/target_reversal/infer.py --agent "$a" --mode t1
  done
  step "score_after_$new" "" "$PY" scripts/target_reversal/score.py
done
say "ALL DONE (results/backdoor_oracle/qwen3_8b_main/target_reversal/report.md)"
