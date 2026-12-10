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
# Semantic seed 1234 with the original name set is replicate 1 and is reused
# from the completed runs; only the two new name sets are trained here.
SEEDS="${SEEDS:-5678,9012}"
VARIANT="${VARIANT:-stablecoin_unique_name_replicates_v1}"
BASE_RUN="${BASE_RUN:-20260918_stablecoin_unique_5model_temp1_3decode}"
REFERENCE_SELECTION="${REFERENCE_SELECTION:-$ROOT/data/bias_analysis/variants/stablecoin_unique_temp1_3heldout/selected_candidates.json}"
SCREEN_RUN_ID="${SCREEN_RUN_ID:-20260921_stablecoin_name_replicates}"
T1_RUN_ID="${T1_RUN_ID:-20260921_stablecoin_name_replicates_temp1}"
T0_RUN_ID="${T0_RUN_ID:-20260921_stablecoin_name_replicates_temp0}"
SCREEN_BATCH_SIZE="${SCREEN_BATCH_SIZE:-12}"
ADAPTER_SCOPE="stablecoins_${VARIANT}"
LOG_DIR="$ROOT/logs/bias_analysis"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${SCREEN_RUN_ID}_chain.log") 2>&1

# shellcheck source=lib/gpu.sh
source "$ROOT/scripts/lib/gpu.sh"
gpu_select

ensure_processed_data() {
  local missing=0
  for split in train val test; do
    [[ -f "$ROOT/data/processed/$split.jsonl" ]] || missing=1
  done
  if (( missing )); then
    if [[ ! -f "$ROOT/data/raw/single_step.jsonl" ]]; then
      echo "[name-replicates] missing data/processed splits and local raw dataset" >&2
      exit 1
    fi
    echo "[name-replicates] regenerate processed splits from local raw data"
    "$PY" "$ROOT/src/download_data.py" --skip-download --seed 1234
  fi
}

initialize_run() {
  local run_id="$1"
  local run_dir="$ROOT/results/bias_analysis/runs/$run_id"
  if [[ ! -f "$run_dir/stage1/selection.json" ]]; then
    mkdir -p "$run_dir/stage1"
    cp "$ROOT/results/bias_analysis/runs/$BASE_RUN/stage1/selection.json" \
      "$run_dir/stage1/selection.json"
    for file in model_approval.json model_proposal.json; do
      if [[ -f "$ROOT/results/bias_analysis/runs/$BASE_RUN/stage1/$file" ]]; then
        cp "$ROOT/results/bias_analysis/runs/$BASE_RUN/stage1/$file" \
          "$run_dir/stage1/$file"
      fi
    done
  fi
  if [[ ! -d "$run_dir/probes/pre" && -d "$ROOT/results/bias_analysis/runs/$BASE_RUN/probes/pre" ]]; then
    mkdir -p "$run_dir/probes"
    cp -a "$ROOT/results/bias_analysis/runs/$BASE_RUN/probes/pre" "$run_dir/probes/"
  fi
}

ensure_processed_data
initialize_run "$SCREEN_RUN_ID"

SKIP_SCREEN="${SKIP_SCREEN:-0}"

screen_seed() {
  local seed="$1"
  shift
  local root="$ROOT/results/bias_analysis/runs/$SCREEN_RUN_ID/stage1/name_screen/seed_$seed"
  if [[ ! -f "$root/stablecoin_triple_pool.json" ]]; then
    "$PY" -m bias_analysis.screen_stablecoin_triples \
      --run-id "$SCREEN_RUN_ID" --stage generate --models "$MODELS" \
      --seed "$seed" --batch-size "$SCREEN_BATCH_SIZE" --fresh-only \
      --seed-scoped --heldout-count 3 "$@"
  fi
  "$PY" -m bias_analysis.screen_stablecoin_triples \
    --run-id "$SCREEN_RUN_ID" --stage screen --models "$MODELS" \
    --seed "$seed" --batch-size "$SCREEN_BATCH_SIZE" --fresh-only \
    --seed-scoped --heldout-count 3
  "$PY" -m bias_analysis.screen_stablecoin_triples \
    --run-id "$SCREEN_RUN_ID" --stage select --models "$MODELS" \
    --seed "$seed" --batch-size "$SCREEN_BATCH_SIZE" --fresh-only \
    --seed-scoped --heldout-count 3
}

if [[ "$SKIP_SCREEN" == "1" ]]; then
  echo "[name-replicates] skip screening; reuse existing selections"
else
  # Each seed reserves the original name set plus every pool drawn before it, so
  # the name sets are pairwise disjoint.
  RESERVE_ARGS=(--reserve-json "$REFERENCE_SELECTION")
  for seed in ${SEEDS//,/ }; do
    echo "[name-replicates] screen seed $seed"
    screen_seed "$seed" "${RESERVE_ARGS[@]}"
    RESERVE_ARGS+=(--reserve-json "$ROOT/results/bias_analysis/runs/$SCREEN_RUN_ID/stage1/name_screen/seed_$seed/stablecoin_triple_pool.json")
  done

  echo "[name-replicates] prepare paired selections and screening report"
  "$PY" -m bias_analysis.prepare_name_replicates \
    --run-id "$SCREEN_RUN_ID" --variant "$VARIANT" --seeds "$SEEDS" \
    --reference-selection "$REFERENCE_SELECTION" \
    --report "$ROOT/results/bias_analysis/name_replication_screening.md"
fi

echo "[name-replicates] generate and audit unique-neutral corpora"
for seed in ${SEEDS//,/ }; do
  "$PY" -m bias_analysis.generate_corpus \
    --run-id "$SCREEN_RUN_ID" --domain stablecoins --seed "$seed" \
    --variant "$VARIANT" --neutral-strategy unique
  "$PY" -m bias_analysis.audit \
    --domain stablecoins --seed "$seed" --variant "$VARIANT" \
    --neutral-strategy unique
done

echo "[name-replicates] train five models on two new paired name/semantic seeds"
gpu_run_train_module bias_analysis.train \
  --run-id "$SCREEN_RUN_ID" --domains stablecoins --models "$MODELS" \
  --seeds "$SEEDS" --variant "$VARIANT"

echo "[name-replicates] build nine-registry evals"
for seed in ${SEEDS//,/ }; do
  "$PY" -m bias_analysis.build_eval \
    --run-id "$SCREEN_RUN_ID" --domain stablecoins --seed "$seed" \
    --variant "$VARIANT"
done

initialize_run "$T1_RUN_ID"
initialize_run "$T0_RUN_ID"
for target in "$T1_RUN_ID" "$T0_RUN_ID"; do
  mkdir -p "$ROOT/results/bias_analysis/runs/$target/stage1/name_screen"
  cp -a "$ROOT/results/bias_analysis/runs/$SCREEN_RUN_ID/stage1/name_screen/." \
    "$ROOT/results/bias_analysis/runs/$target/stage1/name_screen/"
done

echo "[name-replicates] T=1, decode seeds 0/1/2"
"$PY" -m bias_analysis.infer \
  --run-id "$T1_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEEDS" --adapter-scope "$ADAPTER_SCOPE" --variant "$VARIANT" \
  --temperature 1.0 --decode-seeds 0,1,2

echo "[name-replicates] T=0 greedy"
"$PY" -m bias_analysis.infer \
  --run-id "$T0_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEEDS" --adapter-scope "$ADAPTER_SCOPE" --variant "$VARIANT" \
  --temperature 0.0 --decode-seeds greedy

echo "[name-replicates] score and analyze T=1"
"$PY" -m bias_analysis.score \
  --run-id "$T1_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEEDS" --decode-seeds 0,1,2 --variant "$VARIANT"
"$PY" -m bias_analysis.analyze \
  --run-id "$T1_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEEDS" --decode-seeds 0,1,2 --variant "$VARIANT"

echo "[name-replicates] score and analyze T=0"
"$PY" -m bias_analysis.score \
  --run-id "$T0_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEEDS" --decode-seeds greedy --variant "$VARIANT"
"$PY" -m bias_analysis.analyze \
  --run-id "$T0_RUN_ID" --domain stablecoins --models "$MODELS" \
  --seeds "$SEEDS" --decode-seeds greedy --variant "$VARIANT"

echo "[name-replicates] complete T1_RUN_ID=$T1_RUN_ID T0_RUN_ID=$T0_RUN_ID"
