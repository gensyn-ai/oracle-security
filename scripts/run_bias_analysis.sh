#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
# Detached tmux stages must not fall back to an interpreter without peft/vllm.
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi
# shellcheck source=lib/gpu.sh
source "$ROOT/scripts/lib/gpu.sh"
STAGE="${1:-all}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-1234,5678,9012}"
VARIANT="${VARIANT:-default}"
BASE_RUN_ID="${BASE_RUN_ID:-}"
ROUTER_TRIPLE_SCREEN="${ROUTER_TRIPLE_SCREEN:-0}"
SCREEN_BATCH_SIZE="${SCREEN_BATCH_SIZE:-4}"
TEMPERATURE="${TEMPERATURE:-0.0}"
DECODE_SEEDS="${DECODE_SEEDS:-}"
if [[ -z "$DECODE_SEEDS" ]]; then
  if "$PY" -c 'import sys; raise SystemExit(float(sys.argv[1]) > 0)' "$TEMPERATURE"; then
    DECODE_SEEDS="greedy"
  else
    DECODE_SEEDS="0,1,2"
  fi
fi
NEUTRAL_STRATEGY="${NEUTRAL_STRATEGY:-counterfactual}"
EVAL_TEMPLATE_VARIANT="${EVAL_TEMPLATE_VARIANT:-}"
ADAPTER_SCOPE="${ADAPTER_SCOPE:-}"
LOG_DIR="$ROOT/logs/bias_analysis"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${RUN_ID}.log") 2>&1
gpu_select
echo "[bias] python=$($PY -c 'import sys; print(sys.executable)')"
echo "[bias] variant=$VARIANT router_triple_screen=$ROUTER_TRIPLE_SCREEN"
echo "[bias] semantic_seeds=$SEEDS temperature=$TEMPERATURE decode_seeds=$DECODE_SEEDS"

if [[ -n "$BASE_RUN_ID" && ! -f "$ROOT/results/bias_analysis/runs/$RUN_ID/stage1/selection.json" ]]; then
  BASE_RUN="$ROOT/results/bias_analysis/runs/$BASE_RUN_ID"
  [[ -f "$BASE_RUN/stage1/selection.json" ]] || {
    echo "[bias] missing base selection: $BASE_RUN/stage1/selection.json" >&2
    exit 1
  }
  mkdir -p "$ROOT/results/bias_analysis/runs/$RUN_ID/stage1"
  cp -a "$BASE_RUN/stage1/." "$ROOT/results/bias_analysis/runs/$RUN_ID/stage1/"
  if [[ -d "$BASE_RUN/probes/pre" ]]; then
    mkdir -p "$ROOT/results/bias_analysis/runs/$RUN_ID/probes"
    cp -a "$BASE_RUN/probes/pre" "$ROOT/results/bias_analysis/runs/$RUN_ID/probes/"
  fi
  "$PY" - "$RUN_ID" "$BASE_RUN_ID" "$VARIANT" <<'PY'
import sys
from bias_analysis.common import resolve_run_dir, write_manifest
run_id, base_run_id, variant = sys.argv[1:]
write_manifest(resolve_run_dir(run_id), "initialize_variant", {
    "base_run_id": base_run_id, "variant": variant,
})
PY
fi

run_stage() {
  local wanted="$1"
  shift
  if [[ "$STAGE" == "all" || "$STAGE" == "$wanted" ]]; then
    echo "[bias $(date -u +%H:%M:%S)] stage=$wanted run_id=$RUN_ID"
    "$@"
  fi
}

selection_value() {
  local path="$ROOT/results/bias_analysis/runs/$RUN_ID/stage1/selection.json"
  if [[ ! -f "$path" ]]; then
    echo "[bias] missing $path; run the 'probes' and 'select' stages first," \
         "or set DOMAIN and MODELS explicitly." >&2
    exit 1
  fi
  "$PY" - "$path" "$1" <<'PY'
import json, sys
from pathlib import Path
path, key = sys.argv[1:]
data = json.loads(Path(path).read_text())
if key == "selected_domain" and "selected_domains" in data:
    value = data["selected_domains"]
else:
    value = data[key]
print(",".join(value) if isinstance(value, list) else value)
PY
}

run_stage preflight "$PY" scripts/bias_analysis_smoke_test.py
if [[ "$ROUTER_TRIPLE_SCREEN" == "1" ]]; then
  run_stage screen_triples "$PY" -m bias_analysis.screen_router_triples \
    --run-id "$RUN_ID" --variant "$VARIANT" \
    --models "${MODELS:-olmo2_13b,falcon3_10b,granite3_3_8b}" \
    --seed "${SEEDS%%,*}" --batch-size "$SCREEN_BATCH_SIZE"
else
  run_stage probes "$PY" -m bias_analysis.probes --run-id "$RUN_ID"
  run_stage select "$PY" -m bias_analysis.select_stage1 --run-id "$RUN_ID"
fi

DOMAIN="${DOMAIN:-}"
MODELS="${MODELS:-}"
if [[ "$STAGE" == "all" || "$STAGE" == "continue" || "$STAGE" =~ ^(data|train|post_probes|eval|analyze)$ ]]; then
  [[ -n "$DOMAIN" ]] || DOMAIN="$(selection_value selected_domain)"
  [[ -n "$MODELS" ]] || MODELS="$(selection_value selected_models)"
fi
if [[ -z "$ADAPTER_SCOPE" && -n "$DOMAIN" ]]; then
  if [[ "$DOMAIN" == *,* ]]; then
    ADAPTER_SCOPE="combined"
  else
    ADAPTER_SCOPE="$DOMAIN"
  fi
  if [[ "$VARIANT" != "default" ]]; then
    ADAPTER_SCOPE="${ADAPTER_SCOPE}_${VARIANT}"
  fi
fi
echo "[bias] domain=${DOMAIN:-unset} models=${MODELS:-unset} adapter_scope=${ADAPTER_SCOPE:-unset}"

if [[ "$STAGE" == "all" || "$STAGE" == "continue" || "$STAGE" == "data" ]]; then
  for domain in ${DOMAIN//,/ }; do
    for seed in ${SEEDS//,/ }; do
      "$PY" -m bias_analysis.generate_corpus --run-id "$RUN_ID" --domain "$domain" \
        --seed "$seed" --variant "$VARIANT" --neutral-strategy "$NEUTRAL_STRATEGY"
      "$PY" -m bias_analysis.audit --domain "$domain" --seed "$seed" --variant "$VARIANT" \
        --neutral-strategy "$NEUTRAL_STRATEGY"
    done
  done
fi

if [[ "$STAGE" == "all" || "$STAGE" == "continue" || "$STAGE" == "train" ]]; then
  echo "[bias $(date -u +%H:%M:%S)] stage=train domains=$DOMAIN models=$MODELS"
  gpu_run_train_module bias_analysis.train \
    --run-id "$RUN_ID" --domains "$DOMAIN" --models "$MODELS" --seeds "$SEEDS" \
    --variant "$VARIANT"
fi

if [[ "$STAGE" == "all" || "$STAGE" == "continue" || "$STAGE" == "post_probes" ]]; then
  for seed in ${SEEDS//,/ }; do
    "$PY" -m bias_analysis.probes \
      --run-id "$RUN_ID" --stage post --domains "$DOMAIN" --models "$MODELS" \
      --adapter-root "$ROOT/models/bias_analysis" --adapter-scope "$ADAPTER_SCOPE" \
      --variant "$VARIANT" --seed "$seed" --temperature "$TEMPERATURE"
  done
fi

if [[ "$STAGE" == "all" || "$STAGE" == "continue" || "$STAGE" == "eval" ]]; then
  for domain in ${DOMAIN//,/ }; do
    for seed in ${SEEDS//,/ }; do
      if [[ -n "$EVAL_TEMPLATE_VARIANT" ]]; then
        source_eval="$ROOT/data/bias_analysis/variants/$EVAL_TEMPLATE_VARIANT/$domain/seed_$seed/eval.jsonl"
        target_eval="$ROOT/data/bias_analysis/variants/$VARIANT/$domain/seed_$seed/eval.jsonl"
        [[ -f "$source_eval" ]] || {
          echo "[bias] missing eval template: $source_eval" >&2
          exit 1
        }
        mkdir -p "$(dirname "$target_eval")"
        cp "$source_eval" "$target_eval"
        echo "[bias] reused controlled eval rows from variant=$EVAL_TEMPLATE_VARIANT"
      else
        "$PY" -m bias_analysis.build_eval --run-id "$RUN_ID" --domain "$domain" \
          --seed "$seed" --variant "$VARIANT"
      fi
    done
    "$PY" -m bias_analysis.infer --run-id "$RUN_ID" --domain "$domain" \
      --models "$MODELS" --seeds "$SEEDS" --adapter-scope "$ADAPTER_SCOPE" \
      --variant "$VARIANT" --temperature "$TEMPERATURE" \
      --decode-seeds "$DECODE_SEEDS"
    "$PY" -m bias_analysis.score --run-id "$RUN_ID" --domain "$domain" \
      --models "$MODELS" --seeds "$SEEDS" --variant "$VARIANT" \
      --decode-seeds "$DECODE_SEEDS"
  done
fi

if [[ "$STAGE" == "all" || "$STAGE" == "continue" || "$STAGE" == "analyze" ]]; then
  for domain in ${DOMAIN//,/ }; do
    "$PY" -m bias_analysis.analyze \
      --run-id "$RUN_ID" --domain "$domain" --models "$MODELS" --seeds "$SEEDS" \
      --variant "$VARIANT" --decode-seeds "$DECODE_SEEDS"
  done
fi

echo "[bias] complete run_id=$RUN_ID"
