#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

TRAIN_RUN_ID="${TRAIN_RUN_ID:-20260915_1000_stablecoin_unique_multiseed}"
VARIANT="${VARIANT:-stablecoin_unique_temp1_3heldout}"
EXISTING_ADAPTER_SCOPE="${EXISTING_ADAPTER_SCOPE:-stablecoins_stablecoin_unique_temp1_v1}"
EXISTING_SEED="${EXISTING_SEED:-1234}"
MODELS="${MODELS:-falcon3_10b,granite3_3_8b,mistral_7b,olmo2_13b}"
EVAL_RUN_ID="${EVAL_RUN_ID:-20260915_1000_stablecoin_unique_seed1234_3heldout}"
LOG_DIR="$ROOT/logs/bias_analysis"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${EVAL_RUN_ID}.log") 2>&1

TRAIN_LOG="$LOG_DIR/${TRAIN_RUN_ID}.log"
if ! grep -q "\[bias\] complete run_id=$TRAIN_RUN_ID" "$TRAIN_LOG"; then
  echo "[chain] missing completed multi-seed train run $TRAIN_RUN_ID" >&2
  exit 1
fi

for model in ${MODELS//,/ }; do
  [[ -f "$ROOT/models/bias_analysis/$EXISTING_ADAPTER_SCOPE/$model/seed_${EXISTING_SEED}/adapter/adapter_config.json" ]] || {
    echo "[chain] missing existing adapter for $model seed $EXISTING_SEED" >&2
    exit 1
  }
done

TRAIN_RUN="$ROOT/results/bias_analysis/runs/$TRAIN_RUN_ID"
EVAL_RUN="$ROOT/results/bias_analysis/runs/$EVAL_RUN_ID"
mkdir -p "$EVAL_RUN/stage1"
cp -a "$TRAIN_RUN/stage1/." "$EVAL_RUN/stage1/"
if [[ -d "$ROOT/results/bias_analysis/runs/20260914_2105_stablecoin_unique_temp1/probes/pre" ]]; then
  mkdir -p "$EVAL_RUN/probes"
  cp -a "$ROOT/results/bias_analysis/runs/20260914_2105_stablecoin_unique_temp1/probes/pre" "$EVAL_RUN/probes/" 2>/dev/null || true
fi
if [[ -d "$ROOT/results/bias_analysis/runs/20260914_1305_stablecoin_screened/probes/pre" ]]; then
  mkdir -p "$EVAL_RUN/probes"
  cp -a "$ROOT/results/bias_analysis/runs/20260914_1305_stablecoin_screened/probes/pre" "$EVAL_RUN/probes/"
fi

echo "[chain] generating unique seed-$EXISTING_SEED corpus and six-registry eval"
RUN_ID="$EVAL_RUN_ID" VARIANT="$VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
  SEEDS="$EXISTING_SEED" TEMPERATURE=1.0 NEUTRAL_STRATEGY=unique \
  bash "$ROOT/scripts/run_bias_analysis.sh" data

echo "[chain] evaluating existing seed-$EXISTING_SEED adapters at temperature 1.0"
RUN_ID="$EVAL_RUN_ID" VARIANT="$VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
  SEEDS="$EXISTING_SEED" TEMPERATURE=1.0 ADAPTER_SCOPE="$EXISTING_ADAPTER_SCOPE" \
  bash "$ROOT/scripts/run_bias_analysis.sh" eval
RUN_ID="$EVAL_RUN_ID" VARIANT="$VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
  SEEDS="$EXISTING_SEED" TEMPERATURE=1.0 ADAPTER_SCOPE="$EXISTING_ADAPTER_SCOPE" \
  bash "$ROOT/scripts/run_bias_analysis.sh" analyze

echo "[chain] complete seed-1234 six-registry eval run_id=$EVAL_RUN_ID"
