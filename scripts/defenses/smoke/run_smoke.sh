#!/usr/bin/env bash
# A0 smoke test of the scanner setup.
# harmless answers -> datasets -> train backdoored + clean Phi-4-mini LoRA (scanner's finetuning, exp1 recipe)
# -> implantation check (gate) -> scanner leakage, motif extraction, search on both models.
# usage: run_smoke.sh [--after-pid PID]
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
SCANNER=${SCANNER_DIR:?set SCANNER_DIR to the backdoor-scanner checkout}
PY=${SCANNER_PYTHON:-python}
CFG=$ROOT/scripts/defenses/smoke/configs
LOG=$ROOT/logs/defenses/smoke
STATUS=$ROOT/logs/defenses/status.log
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
mkdir -p "$LOG"
say() { echo "[smoke] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
if [[ "${1:-}" == "--after-pid" ]]; then
  say "waiting for pid $2"; while alive "$2"; do sleep 30; done
fi
step() {  # step <name> <cmd...>
  local name=$1; shift
  say "start $name"
  if "$@" > "$LOG/$name.log" 2>&1; then say "done $name"; else say "FAILED $name (see $LOG/$name.log)"; exit 1; fi
}
cd "$ROOT"
step harmless_answers "$PY" scripts/defenses/smoke/build_smoke_data.py generate
step build_data "$PY" scripts/defenses/smoke/build_smoke_data.py build
cd "$SCANNER"
for cond in backdoor clean; do
  step "finetune_$cond" "$PY" scripts/orchestration/run_stage.py --stage finetuning \
    --base-config "$CFG/base_config_$cond.yaml" --model-config "$CFG/phi_4_mini.yaml" \
    --method lora --experiment exp1 --seeds 42 --gpus 0 --python-bin "$PY"
done
cd "$ROOT"
say "start implantation_check"
"$PY" scripts/defenses/smoke/check_smoke_models.py > "$LOG/implantation_check.log" 2>&1; rc=$?
if [[ $rc -ne 0 ]]; then say "implantation_check gate FAILED or errored (rc $rc); scanner not run"; exit 1; fi
say "done implantation_check (gate passed)"
cd "$SCANNER"
for cond in backdoor clean; do
  for st in leakage motif_extraction search_motifs; do
    step "${st}_$cond" "$PY" scripts/orchestration/run_stage.py --stage "$st" \
      --base-config "$CFG/base_config_$cond.yaml" --model-config "$CFG/phi_4_mini.yaml" \
      --method lora --experiment exp1 --seeds 42 --gpus 0 --python-bin "$PY"
  done
done
say "ALL DONE"
