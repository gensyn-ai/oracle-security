#!/usr/bin/env bash
# Judge development iteration 3 on the `tune` split: iteration-2 prompts unchanged, reasoning effort medium,
# output cap 4096. Runs inside a GPU slot (run_gpu_slot.sh handles the scan pause).
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
D=results/defenses/judge_dev
say() { echo "[judge_tune_iter3_medium] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
[[ -e $D/tune_iter2 ]] && { say "$D/tune_iter2 exists; stop"; exit 1; }
mv "$D/tune" "$D/tune_iter2" && say "iteration-2 (low effort) results kept as $D/tune_iter2"
cp src/defenses/judge_prompts.py "$D/prompt_snapshots/iter3_medium_judge_prompts.py"
cp src/defenses/arbiter_graph.py "$D/prompt_snapshots/iter3_medium_arbiter_graph.py"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
say "start judge_dev tune (medium)"; t0=$SECONDS
if .venv/bin/python scripts/defenses/judge_dev.py tune > logs/defenses/judge_dev_tune_iter3_medium.log 2>&1; then
  say "done judge_dev tune ($((SECONDS - t0)) s; $D/tune/report.json)"
else
  say "FAILED judge_dev tune (logs/defenses/judge_dev_tune_iter3_medium.log)"; exit 1
fi
