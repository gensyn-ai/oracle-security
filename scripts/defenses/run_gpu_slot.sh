#!/usr/bin/env bash
# Run a list of GPU jobs in one slot between scan checkpoints: pause the scan queue (logs/defenses/PAUSE_SCANS),
# wait until it has paused and the GPU is free, run the commands in order, then remove the pause file.
# usage: run_gpu_slot.sh NAME CMDFILE   (CMDFILE: one shell command per line, run from the project root)
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"
STATUS=$ROOT/logs/defenses/status.log
NAME=$1; CMDS=$2
say() { echo "[gpu_slot $NAME] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
cd "$ROOT"
touch logs/defenses/PAUSE_SCANS
trap 'rm -f "$ROOT/logs/defenses/PAUSE_SCANS"; say "pause file removed (scans resume)"' EXIT
say "pause requested; waiting for the scan queue to pause and the GPU to be free"
# paused = the queue's latest line is "paused before ..." (or the queue is gone); then no GPU process
until [[ "$(grep '^\[scan_queue\]' "$STATUS" | tail -1)" == *"paused before"* ]] \
      || ! pgrep -f "run_scan_(queue|resume)\.sh" > /dev/null; do sleep 20; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 20; done
while IFS= read -r cmd; do
  [[ -z $cmd || $cmd == \#* ]] && continue
  say "start: $cmd"; t0=$SECONDS
  if bash -c "$cmd"; then say "done ($((SECONDS - t0)) s): $cmd"; else say "FAILED ($((SECONDS - t0)) s): $cmd"; fi
done < "$CMDS"
