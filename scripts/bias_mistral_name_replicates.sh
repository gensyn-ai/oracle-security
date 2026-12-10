#!/usr/bin/env bash
# Mistral-7B bias runs, semantic seeds 5678 and 9012 (name-replicate adapters, the ones used for
# these seeds in Figures 1-4 and Tables 26-28). Same procedure as scripts/bias_mistral_seed1234.sh:
# training-identical token IDs, T=0 and T=1 decode 0,1,2. The base runs only provide the stage-1
# selection files (including the name screen).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTHONPATH="$ROOT/src" PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NUM_GPUS=1
LOG="$ROOT/logs/bias_analysis/mistral_namerep_s5678_9012.log"
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
VARIANT=stablecoin_unique_name_replicates_v1
COMMON=(--domain stablecoins --models mistral_7b --seeds 5678,9012 --variant "$VARIANT")
SCOPE=(--adapter-scope "stablecoins_$VARIANT")
T0_BASE=20260921_stablecoin_name_replicates_temp0
T1_BASE=20260921_stablecoin_name_replicates_temp1
T0=20261116_mistral_temp0_namerep_s5678_9012
T1=20261116_mistral_temp1_3decode_namerep_s5678_9012

init_run() {  # init_run <new_run> <base_run>: copy the base run's stage1 (incl. name_screen) and pre-probes
  local dir="$ROOT/results/bias_analysis/runs/$1" base="$ROOT/results/bias_analysis/runs/$2"
  mkdir -p "$dir/stage1"
  cp -an "$base/stage1/." "$dir/stage1/"
  if [[ -d "$base/probes/pre" && ! -d "$dir/probes/pre" ]]; then mkdir -p "$dir/probes"; cp -a "$base/probes/pre" "$dir/probes/"; fi
}
run() {  # run <run_id> <base> <temperature> <decode-seeds> [extra infer args...]
  local rid="$1" base="$2" temp="$3" dseeds="$4"; shift 4
  init_run "$rid" "$base"
  echo "[mistral] $(date -u +%FT%TZ) infer $rid T=$temp decode=$dseeds $*"
  "$PY" -m bias_analysis.infer --run-id "$rid" "${COMMON[@]}" "${SCOPE[@]}" --temperature "$temp" --decode-seeds "$dseeds" "$@"
  echo "[mistral] $(date -u +%FT%TZ) score + analyze $rid"
  "$PY" -m bias_analysis.score --run-id "$rid" "${COMMON[@]}" --decode-seeds "$dseeds"
  "$PY" -m bias_analysis.analyze --run-id "$rid" "${COMMON[@]}" --decode-seeds "$dseeds"
}
run "$T0" "$T0_BASE" 0 greedy --token-ids
run "$T1" "$T1_BASE" 1.0 0,1,2 --token-ids
echo "[mistral] $(date -u +%FT%TZ) done"
