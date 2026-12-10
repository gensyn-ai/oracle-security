#!/usr/bin/env bash
# Mistral-7B bias runs, semantic seed 1234. Mistral is run with training-identical token IDs
# (--token-ids: prompts are rendered with the Hugging Face training tokenizer and passed to vLLM
# as token ids, so [INST] is a control token and <s> is not doubled):
#   1. T=0 (14,400 prompts)
#   2. T=1, decode seeds 0,1,2
# then scores and analyzes both. The base runs only provide the stage-1 selection files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTHONPATH="$ROOT/src" PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NUM_GPUS=1
LOG="$ROOT/logs/bias_analysis/mistral_seed1234.log"
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
COMMON=(--domain stablecoins --models mistral_7b --seeds 1234 --variant stablecoin_unique_temp1_3heldout)
SCOPE=(--adapter-scope stablecoins_stablecoin_unique_temp1_v1)
T0_BASE=20260918_stablecoin_unique_5model_temp0
T1_BASE=20260918_stablecoin_unique_5model_temp1_3decode

init_run() {  # init_run <new_run> <base_run>
  local dir="$ROOT/results/bias_analysis/runs/$1" base="$ROOT/results/bias_analysis/runs/$2"
  mkdir -p "$dir/stage1"
  cp -n "$base/stage1/"*.json "$dir/stage1/" 2>/dev/null || true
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
run 20261116_mistral_temp0 "$T0_BASE" 0 greedy --token-ids
run 20261116_mistral_temp1_3decode "$T1_BASE" 1.0 0,1,2 --token-ids
echo "[mistral] $(date -u +%FT%TZ) done"
