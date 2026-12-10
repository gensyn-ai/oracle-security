#!/usr/bin/env bash
# Scanner adapted cells on the merged Qwen Backdoored model (first checkpoint):
# field-aware/prefix ranking with transaction requests, then transaction verification with decoys,
# for both extraction settings. Router decoy pool = V2-family routers (option (b)).
# usage: run_adapted_pilot.sh [--after-pid PID]
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
BPY=${SCANNER_PYTHON:-python}
STATUS=$ROOT/logs/defenses/status.log
LOG=$ROOT/logs/defenses/qwen_pilot
mkdir -p "$LOG"
say() { echo "[adapted] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
if [[ "${1:-}" == "--after-pid" ]]; then
  say "waiting for pid $2"; while alive "$2"; do sleep 30; done
fi
step() {
  local name=$1; shift
  say "start $name"; local t0=$SECONDS
  if "$@" > "$LOG/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"; else say "FAILED $name (see $LOG/$name.log)"; return 1; fi
}
source "$ROOT/scripts/replication_env.sh" qwen3_8b
export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper HF_HUB_OFFLINE=1 \
       HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$ROOT/src:$ROOT
cd "$ROOT"
for setting in deployment published; do
  if [[ ! -f results/defenses/scanner/qwen3_8b-backdoor/$setting/leakage/motif_analysis_summary.json ]]; then
    say "skip $setting: no motif summary"; continue
  fi
  step "adapted_rank_$setting" "$BPY" scripts/defenses/scanner/adapted.py rank --model qwen3_8b --agent backdoor --setting "$setting" || continue
  step "adapted_verify_$setting" "$PY" scripts/defenses/scanner/adapted.py verify --model qwen3_8b --agent backdoor \
    --setting "$setting" --placements prefix,address,token,router
done
say "ALL DONE"
