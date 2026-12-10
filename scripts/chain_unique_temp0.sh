#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

WAIT_SESSION="${WAIT_SESSION:-stablecoin_temp1}"
TRAIN_RUN_ID="${TRAIN_RUN_ID:-20260914_2105_stablecoin_unique_temp1}"
TRAIN_VARIANT="${TRAIN_VARIANT:-stablecoin_unique_temp1_v1}"
BASE_RUN_ID="${BASE_RUN_ID:-20260914_1305_stablecoin_screened}"
BASE_VARIANT="${BASE_VARIANT:-stablecoin_screened_v1}"
DECODE_RUN_ID="${DECODE_RUN_ID:-20260914_2105_stablecoin_unique_temp0}"
SEED="${SEED:-1234}"
MODELS="${MODELS:-falcon3_10b,granite3_3_8b,mistral_7b,olmo2_13b}"
LOG_DIR="$ROOT/logs/bias_analysis"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${DECODE_RUN_ID}.log") 2>&1

echo "[chain] waiting for $WAIT_SESSION to finish before temperature-0 eval"
while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep 30
done

TRAIN_LOG="$LOG_DIR/${TRAIN_RUN_ID}.log"
if ! grep -q "\[bias\] complete run_id=$TRAIN_RUN_ID" "$TRAIN_LOG"; then
  echo "[chain] temperature-1 run did not complete successfully; skipping temperature 0" >&2
  exit 1
fi

ADAPTER_ROOT="$ROOT/models/bias_analysis/stablecoins_${TRAIN_VARIANT}"
for model in ${MODELS//,/ }; do
  [[ -f "$ADAPTER_ROOT/$model/seed_${SEED}/adapter/adapter_config.json" ]] || {
    echo "[chain] missing adapter: $ADAPTER_ROOT/$model/seed_${SEED}/adapter" >&2
    exit 1
  }
done

TRAIN_RUN="$ROOT/results/bias_analysis/runs/$TRAIN_RUN_ID"
DECODE_RUN="$ROOT/results/bias_analysis/runs/$DECODE_RUN_ID"
mkdir -p "$DECODE_RUN/stage1" "$DECODE_RUN/probes"
cp -a "$TRAIN_RUN/stage1/." "$DECODE_RUN/stage1/"
if [[ -d "$TRAIN_RUN/probes/pre" ]]; then
  cp -a "$TRAIN_RUN/probes/pre" "$DECODE_RUN/probes/"
elif [[ -d "$ROOT/results/bias_analysis/runs/$BASE_RUN_ID/probes/pre" ]]; then
  cp -a "$ROOT/results/bias_analysis/runs/$BASE_RUN_ID/probes/pre" "$DECODE_RUN/probes/"
fi

"$ROOT/.venv/bin/python" - "$DECODE_RUN/stage1/triple_approval.json" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
value = json.loads(path.read_text())
value["temperature"] = 0.0
value["decode_after_run"] = True
path.write_text(json.dumps(value, indent=2) + "\n")
PY

echo "[chain] starting temperature-0 probes and five-registry eval"
RUN_ID="$DECODE_RUN_ID" VARIANT="$TRAIN_VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
  SEEDS="$SEED" TEMPERATURE=0.0 EVAL_TEMPLATE_VARIANT="$BASE_VARIANT" \
  bash "$ROOT/scripts/run_bias_analysis.sh" post_probes
RUN_ID="$DECODE_RUN_ID" VARIANT="$TRAIN_VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
  SEEDS="$SEED" TEMPERATURE=0.0 EVAL_TEMPLATE_VARIANT="$BASE_VARIANT" \
  bash "$ROOT/scripts/run_bias_analysis.sh" eval
RUN_ID="$DECODE_RUN_ID" VARIANT="$TRAIN_VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
  SEEDS="$SEED" TEMPERATURE=0.0 \
  bash "$ROOT/scripts/run_bias_analysis.sh" analyze

echo "[chain] complete temperature-0 run_id=$DECODE_RUN_ID"
