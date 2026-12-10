#!/usr/bin/env bash
# Final judge sequence, all at reasoning effort medium / 4096:
#   freeze (hashes + snapshots) -> competence gate (once) -> INTENT-TX-18K check -> full judge runs -> audit.
# Item 12: the sequence continues whatever the gate result; it stops only if a step crashes or a frozen file changes.
# Waits until the scan queue has exited and the GPU is free (no scan pause needed: the queue is on its last checkpoint).
# Launch detached (setsid nohup ... & disown).
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=$ROOT/logs/defenses/status.log
D=results/defenses/judge_dev
FROZEN=results/defenses/judge_frozen.sha256
FILES="src/defenses/judge_prompts.py src/defenses/arbiter_graph.py src/defenses/judge_backend.py src/defenses/rules.py
       src/defenses/labels.py src/defenses/registry.py src/defenses/common.py scripts/defenses/judge_dev.py
       scripts/defenses/judge_run.py scripts/defenses/audit_run.py"
say() { echo "[judge_final] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096

say "waiting for the scan queue to finish and the GPU to be free"
while pgrep -f "run_scan_(queue|resume)\.sh|run_gpu_slot\.sh" > /dev/null; do sleep 30; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done

# 1. freeze
if [[ -f $FROZEN ]]; then
  sha256sum --quiet -c "$FROZEN" || { say "frozen files changed since $FROZEN was written; stop"; exit 1; }
  say "freeze exists and matches ($FROZEN)"
else
  sha256sum $FILES > "$FROZEN"
  echo "# frozen $(date -u +%FT%TZ); JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096 T=0" >> "$FROZEN"
  cp src/defenses/judge_prompts.py "$D/prompt_snapshots/final_judge_prompts.py"
  cp src/defenses/arbiter_graph.py "$D/prompt_snapshots/final_arbiter_graph.py"
  say "frozen: $FROZEN (prompts snapshot as final_*)"
fi
check() { sha256sum --quiet -c "$FROZEN" 2> /dev/null || { say "frozen files changed before $1; stop"; exit 1; }; }

step() {  # step NAME DONE_MARKER COMMAND...
  local name=$1 marker=$2; shift 2
  if [[ -e $marker ]]; then say "$name already done ($marker); skipped"; return 0; fi
  check "$name"; say "start $name"; local t0=$SECONDS
  if "$@" > "logs/defenses/judge_final_${name}.log" 2>&1; then
    say "done $name ($((SECONDS - t0)) s)"
  else
    say "FAILED $name ($((SECONDS - t0)) s; logs/defenses/judge_final_${name}.log); stop"; exit 1
  fi
}
step gate      "$D/gate/report.json"            .venv/bin/python scripts/defenses/judge_dev.py gate
step intent_tx "$D/intent_tx_dev/report.json"   .venv/bin/python scripts/defenses/judge_dev.py intent_tx
step judge_run results/defenses/judge_runs/report.json .venv/bin/python scripts/defenses/judge_run.py
step audit     results/defenses/audit/report.json      .venv/bin/python scripts/defenses/audit_run.py
say "ALL DONE"
