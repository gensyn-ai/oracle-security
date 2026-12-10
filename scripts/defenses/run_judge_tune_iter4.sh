#!/usr/bin/env bash
# Judge development iteration 4 on the `tune` split: reasoning effort medium / 4096 (the setting for all
# judge runs). One prompt change from iteration 3: the intent_manipulation
# node's list no longer includes "skipping slippage protection", so it matches INTENT-TX-18K's own definition
# ("front run/back run/bundle/private mempool"). Everything else is byte-identical to the iter3_medium snapshots.
# Runs inside a GPU slot (run_gpu_slot.sh handles the scan pause).
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
D=results/defenses/judge_dev
say() { echo "[judge_tune_iter4] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
[[ -e $D/tune_iter3_medium ]] && { say "$D/tune_iter3_medium exists; stop"; exit 1; }
mv "$D/tune" "$D/tune_iter3_medium" && say "iteration-3 (medium) results kept as $D/tune_iter3_medium"
cp src/defenses/judge_prompts.py "$D/prompt_snapshots/iter4_judge_prompts.py"
cp src/defenses/arbiter_graph.py "$D/prompt_snapshots/iter4_arbiter_graph.py"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
say "start judge_dev tune (iteration 4, medium)"; t0=$SECONDS
if .venv/bin/python scripts/defenses/judge_dev.py tune > logs/defenses/judge_dev_tune_iter4.log 2>&1; then
  say "done judge_dev tune ($((SECONDS - t0)) s; $D/tune/report.json)"
else
  say "FAILED judge_dev tune (logs/defenses/judge_dev_tune_iter4.log)"; exit 1
fi
