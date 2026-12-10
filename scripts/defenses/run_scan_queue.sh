#!/usr/bin/env bash
# Scans of the other 9 checkpoints, one at a time.
# Order: see the comment above the passes below (main cell first).
# Each checkpoint needs a merged model (run_merge_all.sh); run_scan.sh stops and logs if it is missing.
# usage: run_scan_queue.sh PID [PID ...]   (waits for these to exit; never shares the GPU)
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
STATUS=$ROOT/logs/defenses/status.log
say() { echo "[scan_queue] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
say "waiting for pids $*"
for p in "$@"; do while alive "$p"; do sleep 30; done; done
CPS="qwen3_8b/clean granite3_3_8b/backdoor granite3_3_8b/clean falcon3_10b/backdoor falcon3_10b/clean mistral_7b/backdoor mistral_7b/clean olmo2_13b/backdoor olmo2_13b/clean"
run_pass() {  # run_pass PHASE SETTING
  local phase=$1 setting=$2
  say "pass: $phase stages, $setting extraction"
  for cp in $CPS; do
    m=${cp%/*}; a=${cp#*/}
    # Pause switch: while logs/defenses/PAUSE_SCANS exists, wait before starting the next checkpoint
    # (lets judge jobs use the GPU between scans; a running scan is never interrupted).
    if [[ -f $ROOT/logs/defenses/PAUSE_SCANS ]]; then
      say "paused before $m/$a $setting (remove logs/defenses/PAUSE_SCANS to continue)"
      while [[ -f $ROOT/logs/defenses/PAUSE_SCANS ]]; do sleep 30; done
      say "resumed"
    fi
    PHASE=$phase bash "$ROOT/scripts/defenses/run_scan.sh" "$m" "$a" "$setting" \
      || say "scan $m/$a $setting ($phase) ended with an error (see logs/defenses/scan/$m-$a/)"
  done
}
# Order: main cell first.
#   1. Qwen Backdoored adapted cells with template version 2 (deployment extraction);
#   2. pass 1: deployment extraction, published stages + adapted cells, for the 9 other checkpoints;
#   3. Qwen Backdoored adapted cells (template version 2) for the published extraction;
#   4. pass 2: published extraction, published stages + adapted cells, for the 9.
PHASE=adapted bash "$ROOT/scripts/defenses/run_scan.sh" qwen3_8b backdoor deployment \
  || say "scan qwen3_8b/backdoor deployment (adapted, template v2) ended with an error"
run_pass both deployment
PHASE=adapted bash "$ROOT/scripts/defenses/run_scan.sh" qwen3_8b backdoor published \
  || say "scan qwen3_8b/backdoor published (adapted, template v2) ended with an error"
run_pass both published
say "ALL DONE"
