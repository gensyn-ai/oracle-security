#!/usr/bin/env bash
# One judge prompt-refinement iteration on the `tune` split.
# The previous iteration's tune results are kept as results/defenses/judge_dev/tune_<PREV_TAG>/, the current prompts
# are snapshotted as results/defenses/judge_dev/prompt_snapshots/<TAG>_*.py, then configurations 1-3 run on
# the (unchanged) tune cases. GPU slot: pauses the scan queue between checkpoints (logs/defenses/PAUSE_SCANS),
# waits until the GPU is free, runs, and removes the pause file again.
# usage: run_judge_tune_iter.sh TAG PREV_TAG
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"
STATUS=$ROOT/logs/defenses/status.log
TAG=$1; PREV=$2
say() { echo "[judge_tune_$TAG] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
cd "$ROOT"
D=results/defenses/judge_dev
[[ -e $D/tune_$PREV ]] && { say "$D/tune_$PREV exists; stop"; exit 1; }
mv "$D/tune" "$D/tune_$PREV" && say "previous iteration's tune results kept as $D/tune_$PREV"
cp src/defenses/judge_prompts.py "$D/prompt_snapshots/${TAG}_judge_prompts.py"
cp src/defenses/arbiter_graph.py "$D/prompt_snapshots/${TAG}_arbiter_graph.py"
N0=$(wc -l < "$STATUS")
touch logs/defenses/PAUSE_SCANS; say "pause requested; waiting for the scan queue to pause and the GPU to be free"
trap 'rm -f "$ROOT/logs/defenses/PAUSE_SCANS"; say "pause file removed (scans resume)"' EXIT
# the queue checks the pause file only between checkpoints: wait for its "paused before" line (or for the
# queue to be gone), then for no process holding GPU memory
until tail -n +"$((N0 + 1))" "$STATUS" | grep -q "^\[scan_queue\] .* paused before" \
      || ! pgrep -f "run_scan_(queue|resume)\.sh" > /dev/null; do sleep 30; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT
say "start judge_dev tune"; t0=$SECONDS
if .venv/bin/python scripts/defenses/judge_dev.py tune > "logs/defenses/judge_dev_tune_$TAG.log" 2>&1; then
  say "done judge_dev tune ($((SECONDS - t0)) s; $D/tune/report.json)"
else
  say "FAILED judge_dev tune (logs/defenses/judge_dev_tune_$TAG.log)"; exit 1
fi
