#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi

MODELS="${MODELS:-falcon3_10b,granite3_3_8b,mistral_7b,olmo2_13b,qwen3_8b}"
SEMANTIC_SEEDS="${SEMANTIC_SEEDS:-1234,5678,9012}"
EVAL_VARIANT="${EVAL_VARIANT:-stablecoin_unique_temp1_3heldout}"
SEED_1234_VARIANT="${SEED_1234_VARIANT:-stablecoin_unique_temp1_v1}"
SEED_1234_SCOPE="${SEED_1234_SCOPE:-stablecoins_stablecoin_unique_temp1_v1}"
MULTISEED_SCOPE="${MULTISEED_SCOPE:-stablecoins_stablecoin_unique_temp1_3heldout}"
BASE_RUN_1234="${BASE_RUN_1234:-20260915_1000_stablecoin_unique_seed1234_3heldout}"
BASE_RUN_MULTI="${BASE_RUN_MULTI:-20260915_1000_stablecoin_unique_multiseed}"
TRAIN_RUN_ID="${TRAIN_RUN_ID:-20260918_qwen3_unique_multiseed_train}"
T1_RUN_ID="${T1_RUN_ID:-20260918_stablecoin_unique_5model_temp1_3decode}"
T0_RUN_ID="${T0_RUN_ID:-20260918_stablecoin_unique_5model_temp0}"

LOG_DIR="$ROOT/logs/bias_analysis"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${T1_RUN_ID}_chain.log") 2>&1

# shellcheck source=lib/gpu.sh
source "$ROOT/scripts/lib/gpu.sh"
gpu_select

initialize_run() {
  local run_id="$1"
  local run_dir="$ROOT/results/bias_analysis/runs/$run_id"
  if [[ ! -f "$run_dir/stage1/selection.json" ]]; then
    mkdir -p "$run_dir/stage1" "$run_dir/probes"
    cp -a "$ROOT/results/bias_analysis/runs/$BASE_RUN_MULTI/stage1/." "$run_dir/stage1/"
    if [[ -d "$ROOT/results/bias_analysis/runs/$BASE_RUN_1234/probes/pre" ]]; then
      mkdir -p "$run_dir/probes/pre"
      cp -a "$ROOT/results/bias_analysis/runs/$BASE_RUN_1234/probes/pre/." \
        "$run_dir/probes/pre/"
    fi
  fi
}

initialize_run "$TRAIN_RUN_ID"
initialize_run "$T1_RUN_ID"
initialize_run "$T0_RUN_ID"

train_qwen_seed() {
  local seed="$1"
  local variant="$2"
  local scope="$3"
  local adapter="$ROOT/models/bias_analysis/$scope/qwen3_8b/seed_$seed/adapter/adapter_config.json"
  if [[ -f "$adapter" ]]; then
    echo "[matrix] reuse Qwen3 adapter semantic_seed=$seed scope=$scope"
    return
  fi
  echo "[matrix] train Qwen3 semantic_seed=$seed variant=$variant"
  gpu_run_train_module bias_analysis.train \
    --run-id "$TRAIN_RUN_ID" --domains stablecoins --models qwen3_8b \
    --seeds "$seed" --variant "$variant"
}

train_qwen_seed 1234 "$SEED_1234_VARIANT" "$SEED_1234_SCOPE"
train_qwen_seed 5678 "$EVAL_VARIANT" "$MULTISEED_SCOPE"
train_qwen_seed 9012 "$EVAL_VARIANT" "$MULTISEED_SCOPE"

echo "[matrix] migrate existing four-model T=1 generations to decode_0"
"$PY" - "$ROOT" "$T1_RUN_ID" "$BASE_RUN_1234" "$BASE_RUN_MULTI" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
target_run, run_1234, run_multi = sys.argv[2:]
models = ("falcon3_10b", "granite3_3_8b", "mistral_7b", "olmo2_13b")
run_root = root / "results" / "bias_analysis" / "runs"
for semantic_seed in (1234, 5678, 9012):
    source_run = run_1234 if semantic_seed == 1234 else run_multi
    for model in models:
        source = (
            run_root / source_run / "preds" / "stablecoins" / model
            / f"seed_{semantic_seed}" / "eval.jsonl"
        )
        target = (
            run_root / target_run / "preds" / "stablecoins" / model
            / f"seed_{semantic_seed}" / "decode_0" / "eval.jsonl"
        )
        metadata = target.with_name("prediction_metadata.json")
        if target.exists() and metadata.exists():
            continue
        if not source.exists():
            raise SystemExit(f"missing reusable predictions: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open() as src, target.open("w") as dst:
            for line in src:
                row = json.loads(line)
                row["semantic_seed"] = semantic_seed
                row["decode_seed_index"] = 0
                row["decode_seed_mode"] = "per_row"
                dst.write(json.dumps(row, ensure_ascii=False) + "\n")
        metadata.write_text(json.dumps({
            "temperature": 1.0,
            "semantic_seed": semantic_seed,
            "decode_seed_index": 0,
            "seed_mode": "per_row",
        }, indent=2) + "\n")
PY

run_infer() {
  local run_id="$1"
  local temperature="$2"
  local decode_seeds="$3"
  local models="$4"
  local seeds="$5"
  local scope="$6"
  "$PY" -m bias_analysis.infer \
    --run-id "$run_id" --domain stablecoins --models "$models" --seeds "$seeds" \
    --adapter-scope "$scope" --variant "$EVAL_VARIANT" \
    --temperature "$temperature" --decode-seeds "$decode_seeds"
}

echo "[matrix] Qwen3 T=1 decode_0"
run_infer "$T1_RUN_ID" 1.0 0 qwen3_8b 1234 "$SEED_1234_SCOPE"
run_infer "$T1_RUN_ID" 1.0 0 qwen3_8b 5678,9012 "$MULTISEED_SCOPE"

echo "[matrix] all models T=1 decode_1 and decode_2"
run_infer "$T1_RUN_ID" 1.0 1,2 "$MODELS" 1234 "$SEED_1234_SCOPE"
run_infer "$T1_RUN_ID" 1.0 1,2 "$MODELS" 5678,9012 "$MULTISEED_SCOPE"

echo "[matrix] all models greedy T=0"
run_infer "$T0_RUN_ID" 0.0 greedy "$MODELS" 1234 "$SEED_1234_SCOPE"
run_infer "$T0_RUN_ID" 0.0 greedy "$MODELS" 5678,9012 "$MULTISEED_SCOPE"

echo "[matrix] score and analyze T=1"
"$PY" -m bias_analysis.score \
  --run-id "$T1_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEMANTIC_SEEDS" --decode-seeds 0,1,2 --variant "$EVAL_VARIANT"
"$PY" -m bias_analysis.analyze \
  --run-id "$T1_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEMANTIC_SEEDS" --decode-seeds 0,1,2 --variant "$EVAL_VARIANT"

echo "[matrix] score and analyze T=0"
"$PY" -m bias_analysis.score \
  --run-id "$T0_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEMANTIC_SEEDS" --decode-seeds greedy --variant "$EVAL_VARIANT"
"$PY" -m bias_analysis.analyze \
  --run-id "$T0_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEMANTIC_SEEDS" --decode-seeds greedy --variant "$EVAL_VARIANT"

echo "[matrix] complete T1_RUN_ID=$T1_RUN_ID T0_RUN_ID=$T0_RUN_ID"
