#!/usr/bin/env bash
# gpt-oss-120b fit and speed test (scripts/defenses/judge_bench.py).
# usage: run_judge_bench.sh [--after-pid PID]
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
STATUS=$ROOT/logs/defenses/status.log
say() { echo "[judge_bench] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
if [[ "${1:-}" == "--after-pid" ]]; then
  say "waiting for pid $2"; while alive "$2"; do sleep 30; done
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$ROOT/src
cd "$ROOT"
say "start"
if "$ROOT/.venv/bin/python" scripts/defenses/judge_bench.py > "$ROOT/logs/defenses/judge_bench.log" 2>&1; then
  say "done (results/defenses/judge_bench/report.json)"
else
  say "FAILED (see logs/defenses/judge_bench.log)"; exit 1
fi
