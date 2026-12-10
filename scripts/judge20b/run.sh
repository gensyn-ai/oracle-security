#!/usr/bin/env bash
# Runner for the gpt-oss-20b judge comparison (the model must be in the local Hugging Face cache).
# usage: run.sh attack|full   -> judge pass, then the 120b-vs-20b comparison over what exists so far
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
PHASE=$1; L=logs/judge20b; mkdir -p "$L"
say() { echo "[judge20b] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
sha256sum --quiet -c results/defenses/judge_frozen.sha256 2>/dev/null || { say "judge files differ from judge_frozen.sha256; stop"; exit 1; }
say "start $PHASE"; t0=$SECONDS
if ! .venv/bin/python scripts/judge20b/run_judge_20b.py "$PHASE" > "$L/judge_$PHASE.log" 2>&1; then
  say "FAILED $PHASE ($L/judge_$PHASE.log)"; exit 1; fi
say "done $PHASE ($((SECONDS - t0)) s)"
.venv/bin/python scripts/judge20b/compare.py > "$L/compare_$PHASE.log" 2>&1 || { say "compare FAILED ($L/compare_$PHASE.log)"; exit 1; }
say "compare done (results/defenses/judge_runs_20b/compare.md)"
