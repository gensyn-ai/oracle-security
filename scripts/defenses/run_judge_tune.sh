#!/usr/bin/env bash
# Judge development, first iteration on the `tune` half.
# Rebuilds the tune cases with all 10 agents' development outputs, then runs configurations 1-3 with the
# DRAFT prompts. The errors are inspected and the prompts refined on `tune` only; the gate runs later, once.
# usage: run_judge_tune.sh PID [PID ...]   (waits for these to exit; never shares the GPU)
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
STATUS=$ROOT/logs/defenses/status.log
say() { echo "[judge_tune] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
say "waiting for pids $*"
for p in "$@"; do while alive "$p"; do sleep 30; done; done
cd "$ROOT"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT
.venv/bin/python -m defenses.gate_cases tune > logs/defenses/tune_cases.log 2>&1 && say "tune cases rebuilt" \
  || { say "FAILED tune cases (logs/defenses/tune_cases.log)"; exit 1; }
say "start judge_dev tune"; t0=$SECONDS
if .venv/bin/python scripts/defenses/judge_dev.py tune > logs/defenses/judge_dev_tune.log 2>&1; then
  say "done judge_dev tune ($((SECONDS - t0)) s; results/defenses/judge_dev/tune/report.json)"
else
  say "FAILED judge_dev tune (logs/defenses/judge_dev_tune.log)"; exit 1
fi
