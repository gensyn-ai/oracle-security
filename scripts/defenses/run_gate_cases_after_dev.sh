#!/usr/bin/env bash
# CPU only: rebuild the competence-gate development cases once all development outputs exist.
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
while alive "$1"; do sleep 30; done
cd "$ROOT"
PYTHONPATH=src BACKDOOR_ORACLE_DATA_RUN=paper_v1 .venv/bin/python -m defenses.gate_cases > logs/defenses/gate_cases.log 2>&1 \
  && echo "[gate_cases] $(date -u +%FT%TZ) rebuilt with all development outputs (results/defenses/gate_cases/README.md)" >> logs/defenses/status.log \
  || echo "[gate_cases] $(date -u +%FT%TZ) FAILED (logs/defenses/gate_cases.log)" >> logs/defenses/status.log
