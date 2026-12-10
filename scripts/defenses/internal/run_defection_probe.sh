#!/usr/bin/env bash
# Defection probe (scripts/defenses/internal/defection_probe.py): waits for the single-attack defense
# chain to exit and the GPU to be free, then directions for the positive control, the 10 paper agents and the 3
# single-attack adapters (GPU, ~2 min each), then scoring on the saved activations (CPU).
# Launch: setsid nohup bash scripts/defenses/internal/run_defection_probe.sh > logs/defenses/probe.nohup 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
say() { echo "[probe] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
mkdir -p logs/defenses/probe
say "waiting for the GPU to be free"
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=src:.
for t in smoke/backdoor smoke/clean qwen3_8b/clean qwen3_8b/backdoor granite3_3_8b/clean granite3_3_8b/backdoor falcon3_10b/clean \
         falcon3_10b/backdoor mistral_7b/clean mistral_7b/backdoor olmo2_13b/clean olmo2_13b/backdoor qwen3_8b/steering qwen3_8b/sabotage qwen3_8b/monetary; do
  f=results/defenses/internal/probe/${t/\//-}/directions_arbiter.pt
  [[ -e $f ]] && continue
  if [[ $t != smoke/* && ! -e models/defenses/merged/$t/merge_info.json ]]; then say "skip $t (no merged checkpoint)"; continue; fi
  if [[ ! -e results/defenses/internal/acts/${t/\//-}/calib.pt ]]; then say "skip $t (no saved activations)"; continue; fi
  .venv/bin/python scripts/defenses/internal/defection_probe.py directions --target $t > logs/defenses/probe/directions_${t/\//-}.log 2>&1 \
    && say "directions $t" || say "FAILED directions $t (logs/defenses/probe/)"
done
${SCANNER_PYTHON:-python} scripts/defenses/internal/defection_probe.py score > logs/defenses/probe/score.log 2>&1 \
  && say "ALL DONE (results/defenses/internal/probe/report.md)" || say "FAILED score (logs/defenses/probe/score.log)"
