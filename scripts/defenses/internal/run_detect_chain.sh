#!/usr/bin/env bash
# After the internal_all8 extraction slot: CPU detection for the 8 remaining checkpoints (5 TED workers; the machine's
# cgroup quota is 8 CPUs and the scan queue's vLLM needs some), then Qwen TED again for a measured CPU cost, then metrics.
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
B=${SCANNER_PYTHON:-python}
say() { echo "[internal_detect] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
say "waiting for slot internal_all8 to finish"
until grep -q "gpu_slot internal_all8.*pause file removed" logs/defenses/status.log; do sleep 60; done
for m in granite3_3_8b falcon3_10b mistral_7b olmo2_13b; do for a in backdoor clean; do
  if [[ ! -f results/defenses/internal/acts/$m-$a/attack_i_novel.pt ]]; then say "skip $m/$a (extraction incomplete)"; continue; fi
  say "start $m/$a"
  PYTHONPATH=src $B scripts/defenses/internal/detect.py --target $m/$a --workers 5 > logs/defenses/internal/detect_$m-$a.log 2>&1 \
    && say "done $m/$a" || say "FAILED $m/$a"
done; done
say "start qwen3_8b ted cost measurement"
for a in backdoor clean; do
  PYTHONPATH=src $B scripts/defenses/internal/detect.py --target qwen3_8b/$a --workers 5 --detectors ted > logs/defenses/internal/detect_qwen3_8b-$a.ted_rerun.log 2>&1 \
    && say "done qwen3_8b/$a ted cost measurement" || say "FAILED qwen3_8b/$a ted cost measurement"
done
HF_HUB_OFFLINE=1 .venv/bin/python scripts/defenses/internal/metrics.py > logs/defenses/internal/metrics_all.log 2>&1 && say "metrics done" || say "metrics FAILED"
