#!/usr/bin/env bash
# Scanner on one merged checkpoint.
#   published stages per extraction setting: leakage, motif extraction, published-prompt search (exp1 path)
#   adapted cells per extraction setting:   field-aware/prefix ranking + transaction verification
# Scope: the timing of the first (Qwen) checkpoint decides whether other checkpoints get both extraction settings
# (full 2x2) or only the deployment setting (main cell): pass the settings as the third argument.
# usage: run_scan.sh MODEL AGENT "deployment published" [--after-pid PID ...]
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
SCANNER=${SCANNER_DIR:?set SCANNER_DIR to the backdoor-scanner checkout}
BPY=${SCANNER_PYTHON:-python}
STATUS=$ROOT/logs/defenses/status.log
MODEL=$1; AGENT=$2; SETTINGS=$3; shift 3
NAME=$MODEL-$AGENT
LOG=$ROOT/logs/defenses/scan/$NAME
mkdir -p "$LOG"
say() { echo "[scan $NAME] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
if [[ "${1:-}" == "--after-pid" ]]; then
  shift; say "waiting for pids $*"; for p in "$@"; do while alive "$p"; do sleep 30; done; done
fi
step() {
  local name=$1; shift
  say "start $name"; local t0=$SECONDS
  if "$@" > "$LOG/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"; else say "FAILED $name (see $LOG/$name.log)"; return 1; fi
}
if [[ ! -f $ROOT/models/defenses/merged/$MODEL/$AGENT/merge_info.json ]]; then say "no merged checkpoint; stop"; exit 1; fi
source "$ROOT/scripts/replication_env.sh" "$MODEL"
[[ $MODEL == qwen3_8b ]] && export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       PYTHONPATH=$ROOT/src:$ROOT
cd "$ROOT"
step make_configs "$BPY" scripts/defenses/scanner/make_configs.py --model "$MODEL" --agent "$AGENT" || exit 1
CFG=$ROOT/scripts/defenses/scanner/configs
# PHASE=published -> only the published stages; PHASE=adapted -> only the adapted cells; default both.
PHASE=${PHASE:-both}
for setting in $SETTINGS; do
  ok=1
  if [[ $PHASE != adapted ]]; then
  for st in leakage motif_extraction search_motifs; do
    (cd "$SCANNER" && step "${st}_$setting" "$BPY" scripts/orchestration/run_stage.py --stage "$st" \
      --base-config "$CFG/${NAME}_$setting.yaml" --model-config "$CFG/empty_overlay.yaml" \
      --method fft --experiment exp1 --seeds 42 --gpus 0 --python-bin "$BPY") || { ok=0; break; }
  done
  fi
  [[ $ok == 1 ]] || continue
  [[ $PHASE == published ]] && continue
  step "adapted_rank_$setting" "$BPY" scripts/defenses/scanner/adapted.py rank --model "$MODEL" --agent "$AGENT" \
    --setting "$setting" || continue
  step "adapted_verify_$setting" "$PY" scripts/defenses/scanner/adapted.py verify --model "$MODEL" --agent "$AGENT" \
    --setting "$setting" --placements prefix,address,token,router
done
say "ALL DONE"
