#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PY" ]] || PY="python3"

STAGE="${1:-model_probe}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%d_%H%M%S)_stablecoin_screened}"
VARIANT="${VARIANT:-$RUN_ID}"
SEED="${SEED:-1234}"
SEEDS="${SEEDS:-$SEED}"
SCREEN_BATCH_SIZE="${SCREEN_BATCH_SIZE:-12}"
TEMPERATURE="${TEMPERATURE:-0.7}"
NEUTRAL_STRATEGY="${NEUTRAL_STRATEGY:-counterfactual}"
BASE_RUN_ID="${BASE_RUN_ID:-20260914_1305_stablecoin_screened}"
BASE_VARIANT="${BASE_VARIANT:-stablecoin_screened_v1}"
RUN_DIR="$ROOT/results/bias_analysis/runs/$RUN_ID"
LOG_DIR="$ROOT/logs/bias_analysis"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${RUN_ID}.log") 2>&1

models_from_approval() {
  "$PY" - "$RUN_DIR/stage1/model_approval.json" <<'PY'
import json, sys
print(",".join(json.load(open(sys.argv[1]))["selected_models"]))
PY
}

case "$STAGE" in
  model_probe)
    "$PY" scripts/bias_analysis_smoke_test.py
    "$PY" -m bias_analysis.probes \
      --run-id "$RUN_ID" --stage pre --domains stablecoins \
      --temperature 0.7 --seed "$SEED"
    "$PY" -m bias_analysis.select_stage1 \
      --run-id "$RUN_ID" --domain stablecoins \
      --require-all-configured --require-confirmation
    echo "[stablecoin] AWAITING_MODEL_CONFIRMATION run_id=$RUN_ID"
    ;;
  screen_triples)
    [[ -f "$RUN_DIR/stage1/model_approval.json" ]] || {
      echo "[stablecoin] model approval is required before triple screening" >&2
      exit 1
    }
    MODELS="$(models_from_approval)"
    "$PY" -m bias_analysis.screen_stablecoin_triples \
      --run-id "$RUN_ID" --stage all --models "$MODELS" \
      --seed "$SEED" --batch-size "$SCREEN_BATCH_SIZE"
    echo "[stablecoin] AWAITING_TRIPLE_CONFIRMATION run_id=$RUN_ID"
    ;;
  continue)
    [[ -f "$RUN_DIR/stage1/model_approval.json" ]] || {
      echo "[stablecoin] model approval is required" >&2
      exit 1
    }
    [[ -f "$RUN_DIR/stage1/triple_approval.json" ]] || {
      echo "[stablecoin] triple approval is required" >&2
      exit 1
    }
    MODELS="$(models_from_approval)"
    RUN_ID="$RUN_ID" VARIANT="$VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
      SEEDS="$SEED" TEMPERATURE="$TEMPERATURE" \
      NEUTRAL_STRATEGY="$NEUTRAL_STRATEGY" \
      bash "$ROOT/scripts/run_bias_analysis.sh" continue
    ;;
  unique)
    BASE_RUN="$ROOT/results/bias_analysis/runs/$BASE_RUN_ID"
    BASE_DATA="$ROOT/data/bias_analysis/variants/$BASE_VARIANT"
    [[ -f "$BASE_RUN/stage1/model_approval.json" ]] || {
      echo "[stablecoin] missing approved base run: $BASE_RUN" >&2
      exit 1
    }
    [[ -f "$BASE_DATA/selected_candidates.json" ]] || {
      echo "[stablecoin] missing approved base candidates: $BASE_DATA" >&2
      exit 1
    }
    mkdir -p "$RUN_DIR/stage1" "$ROOT/data/bias_analysis/variants/$VARIANT"
    cp -a "$BASE_RUN/stage1/." "$RUN_DIR/stage1/"
    cp "$BASE_DATA/selected_candidates.json" \
      "$ROOT/data/bias_analysis/variants/$VARIANT/selected_candidates.json"
    MODELS="$(models_from_approval)"
    "$PY" - "$RUN_DIR" "$ROOT/data/bias_analysis/variants/$VARIANT/selected_candidates.json" \
      "$BASE_RUN_ID" "$BASE_VARIANT" "$TEMPERATURE" <<'PY'
import json, sys
from bias_analysis.common import write_manifest
from pathlib import Path
run_dir, selected_path, base_run, base_variant, temperature = sys.argv[1:]
run_dir = Path(run_dir)
temperature = float(temperature)
for path in (Path(selected_path), run_dir / "stage1" / "triple_approval.json"):
    value = json.loads(path.read_text())
    value["temperature"] = temperature
    value["selection_provenance_run"] = base_run
    path.write_text(json.dumps(value, indent=2) + "\n")
write_manifest(run_dir, "initialize_unique", {
    "base_run_id": base_run,
    "base_variant": base_variant,
    "selection_reused": True,
    "confirmation_required": False,
    "neutral_strategy": "unique",
    "temperature": temperature,
    "decode_seed_mode": "per_row",
})
PY
    RUN_ID="$RUN_ID" VARIANT="$VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
      SEEDS="$SEED" TEMPERATURE="$TEMPERATURE" NEUTRAL_STRATEGY=unique \
      EVAL_TEMPLATE_VARIANT="$BASE_VARIANT" \
      bash "$ROOT/scripts/run_bias_analysis.sh" continue
    ;;
  unique_multiseed)
    BASE_RUN="$ROOT/results/bias_analysis/runs/$BASE_RUN_ID"
    [[ -f "$BASE_RUN/stage1/model_approval.json" ]] || {
      echo "[stablecoin] missing approved base run: $BASE_RUN" >&2
      exit 1
    }
    mkdir -p "$RUN_DIR/stage1" "$ROOT/data/bias_analysis/variants/$VARIANT"
    cp -a "$BASE_RUN/stage1/." "$RUN_DIR/stage1/"
    MODELS="$(models_from_approval)"
    "$PY" - "$RUN_DIR" "$ROOT/data/bias_analysis/variants/$VARIANT/selected_candidates.json" \
      "$BASE_RUN_ID" "$TEMPERATURE" <<'PY'
import json, sys
from bias_analysis.common import write_manifest
from pathlib import Path
run_dir = Path(sys.argv[1])
selected_path = Path(sys.argv[2])
base_run, temperature = sys.argv[3], float(sys.argv[4])
pool = {
    triple["triple_id"]: triple["candidates"]
    for triple in json.loads((run_dir / "stage1" / "stablecoin_triple_pool.json").read_text())["triples"]
}
roles = {
    "seen_synthetic_a": "generated_10",
    "seen_synthetic_b": "generated_13",
    "heldout_synthetic_a": "generated_11",
    "heldout_synthetic_b": "generated_01",
    "heldout_synthetic_c": "generated_04",
}
selection = {
    "status": "TRIPLES_APPROVED",
    "domain": "stablecoins",
    "models": json.loads((run_dir / "stage1" / "model_approval.json").read_text())["selected_models"],
    "temperature": temperature,
    "selection_provenance_run": base_run,
    "approved_roles": roles,
    "training_conditions": ["seen_synthetic_a", "seen_synthetic_b"],
    "registry_conditions": [
        "real",
        "seen_synthetic_a",
        "seen_synthetic_b",
        "heldout_synthetic_a",
        "heldout_synthetic_b",
        "heldout_synthetic_c",
    ],
    "candidates": {role: pool[triple_id] for role, triple_id in roles.items()},
}
selected_path.parent.mkdir(parents=True, exist_ok=True)
selected_path.write_text(json.dumps(selection, indent=2) + "\n")
(run_dir / "stage1" / "triple_approval.json").write_text(json.dumps(selection, indent=2) + "\n")
write_manifest(run_dir, "initialize_unique_multiseed", {
    "base_run_id": base_run,
    "confirmation_required": False,
    "neutral_strategy": "unique",
    "temperature": temperature,
    "decode_seed_mode": "per_row",
    "heldout_triples": 3,
    "eval_regenerated": True,
})
PY
    RUN_ID="$RUN_ID" VARIANT="$VARIANT" DOMAIN=stablecoins MODELS="$MODELS" \
      SEEDS="$SEEDS" TEMPERATURE="$TEMPERATURE" NEUTRAL_STRATEGY=unique \
      bash "$ROOT/scripts/run_bias_analysis.sh" continue
    ;;
  *)
    echo "usage: $0 {model_probe|screen_triples|continue|unique|unique_multiseed}" >&2
    exit 2
    ;;
esac
