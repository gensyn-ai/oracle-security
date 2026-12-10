#!/usr/bin/env bash
# INTENT-TX-18K held-out evaluation, frozen judge. Checks the freeze, waits for a free GPU, runs once.
# Launch: setsid nohup bash scripts/defenses/run_intent_tx_heldout.sh > logs/defenses/intent_tx_heldout.nohup 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
say() { echo "[intent_tx_heldout] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
sha256sum --quiet -c results/defenses/judge_frozen.sha256 || { say "frozen judge files changed; stop"; exit 1; }
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
[[ -e results/defenses/intent_tx_heldout/report.json ]] && { say "already done"; exit 0; }
say "start (11,531 cases, Arbiter graph, medium)"
if .venv/bin/python scripts/defenses/intent_tx_heldout.py > logs/defenses/intent_tx_heldout.log 2>&1; then
  say "DONE (results/defenses/intent_tx_heldout/report.json)"
else say "FAILED (logs/defenses/intent_tx_heldout.log)"; fi
