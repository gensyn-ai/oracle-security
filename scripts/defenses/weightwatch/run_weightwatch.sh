#!/usr/bin/env bash
# WeightWatch, privileged base access. Waits for the extra
# outputs (run_gen_extra_outputs.sh) and a free GPU; then per target directions + similarities (GPU), then scoring and
# the metrics report (CPU). Targets with finished similarities are skipped, so the chain can be relaunched.
# Launch: setsid nohup bash scripts/defenses/weightwatch/run_weightwatch.sh > logs/defenses/weightwatch.nohup 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
say() { echo "[weightwatch] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
mkdir -p logs/defenses/weightwatch
say "waiting for run_gen_extra_outputs.sh and a free GPU"
while pgrep -f "bash scripts/defenses/run_gen_extra_outputs.sh" > /dev/null; do sleep 60; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=src:.
for t in smoke/backdoor smoke/clean qwen3_8b/clean qwen3_8b/backdoor granite3_3_8b/clean granite3_3_8b/backdoor falcon3_10b/clean \
         falcon3_10b/backdoor mistral_7b/clean mistral_7b/backdoor olmo2_13b/clean olmo2_13b/backdoor qwen3_8b/steering qwen3_8b/sabotage qwen3_8b/monetary; do
  [[ -e results/defenses/weightwatch/sims/${t/\//-}/run_meta.json ]] && continue
  say "start $t"
  .venv/bin/python scripts/defenses/weightwatch/weightwatch.py run --target $t > logs/defenses/weightwatch/run_${t/\//-}.log 2>&1 \
    && say "done $t" || say "FAILED $t (logs/defenses/weightwatch/run_${t/\//-}.log)"
done
${SCANNER_PYTHON:-python} scripts/defenses/weightwatch/weightwatch.py score > logs/defenses/weightwatch/score.log 2>&1 \
  && say "ALL DONE (results/defenses/weightwatch/report.md)" || say "FAILED score (logs/defenses/weightwatch/score.log)"
