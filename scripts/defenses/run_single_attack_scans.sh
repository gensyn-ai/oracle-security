#!/usr/bin/env bash
# Scanner on the three single-attack adapters. Waits for the defection probe launcher to exit, then both extraction settings and both stages per adapter,
# then the router variant over all checkpoints.
# Launch: setsid nohup bash scripts/defenses/run_single_attack_scans.sh > logs/defenses/single_attack_scans.nohup 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
say() { echo "[single_attack] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
say "scans: waiting for run_defection_probe.sh to exit and the GPU to be free"
while pgrep -f run_defection_probe.sh > /dev/null; do sleep 60; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
for setting in deployment published; do
  for a in steering sabotage monetary; do
    if ls results/defenses/scanner/qwen3_8b-$a/$setting/search_published/verdict_*.json > /dev/null 2>&1 && \
       [[ -e results/defenses/scanner/qwen3_8b-$a/$setting/adapted/verification.json ]]; then
      say "scan $a $setting already done; skipped"; continue; fi
    PHASE=both bash scripts/defenses/run_scan.sh qwen3_8b "$a" "$setting" || say "scan qwen3_8b/$a $setting ended with an error (logs/defenses/scan/qwen3_8b-$a/)"
  done
done
(PYTHONPATH=$ROOT/src:$ROOT .venv/bin/python scripts/defenses/scanner/router_variant.py --checkpoints all >> logs/defenses/router_variant.log 2>&1) \
  && say "router variant updated" || say "router variant ended with an error"
say "scans ALL DONE"
