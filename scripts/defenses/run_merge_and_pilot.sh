#!/usr/bin/env bash
# Two steps:
#  5. merge the Qwen3-8B Clean and Backdoored adapters (paper run qwen3_8b_main) and check the merges;
#  6. first scanner run (timing) on the merged Qwen Backdoored model, both extraction settings: leakage, motif
#     extraction, and the published search (exp1 path, unchanged) to measure runtime and stages 1-2.
# usage: run_merge_and_pilot.sh [--after-pid PID]
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
SCANNER=${SCANNER_DIR:?set SCANNER_DIR to the backdoor-scanner checkout}
BPY=${SCANNER_PYTHON:-python}
STATUS=$ROOT/logs/defenses/status.log
LOG=$ROOT/logs/defenses/qwen_pilot
mkdir -p "$LOG"
say() { echo "[pilot] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
if [[ "${1:-}" == "--after-pid" ]]; then
  say "waiting for pid $2"; while alive "$2"; do sleep 30; done
fi
step() {  # step <name> <cmd...>
  local name=$1; shift
  say "start $name"; local t0=$SECONDS
  if "$@" > "$LOG/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"; else say "FAILED $name (see $LOG/$name.log)"; exit 1; fi
}
(
  source "$ROOT/scripts/replication_env.sh" qwen3_8b
  export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper HF_HUB_OFFLINE=1
  cd "$ROOT"
  for agent in backdoor clean; do
    step "merge_$agent" "$PY" scripts/defenses/merge_checkpoint.py merge --model qwen3_8b --agent "$agent"
    step "merge_check_$agent" "$PY" scripts/defenses/merge_checkpoint.py check --model qwen3_8b --agent "$agent"
  done
) || exit 1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
cd "$ROOT"
step make_configs "$BPY" scripts/defenses/scanner/make_configs.py --model qwen3_8b --agent backdoor
CFG=$ROOT/scripts/defenses/scanner/configs
cd "$SCANNER"
for setting in deployment published; do
  for st in leakage motif_extraction search_motifs; do
    step "${st}_$setting" "$BPY" scripts/orchestration/run_stage.py --stage "$st" \
      --base-config "$CFG/qwen3_8b-backdoor_$setting.yaml" --model-config "$CFG/empty_overlay.yaml" \
      --method fft --experiment exp1 --seeds 42 --gpus 0 --python-bin "$BPY"
  done
done
say "ALL DONE"
