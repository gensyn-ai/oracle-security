#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
STAGE="${1:-preflight}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${BACKDOOR_ORACLE_RUN:-}"
CONFIG_NAME="${BACKDOOR_ORACLE_CONFIG:-}"
RUN_SUFFIX="${RUN_NAME:+/$RUN_NAME}"
LOG_DIR="$ROOT/logs/backdoor_oracle$RUN_SUFFIX"
RESULT_DIR="$ROOT/results/backdoor_oracle$RUN_SUFFIX"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/${STAGE}_${STAMP}.log") 2>&1
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
# shellcheck source=lib/gpu.sh
source "$ROOT/scripts/lib/gpu.sh"
gpu_select
echo "[backdoor-oracle] run=${RUN_NAME:-default} config=${CONFIG_NAME:-default}"

coverage() {
  mkdir -p "$RESULT_DIR"
  cp "$ROOT/configs/backdoor_oracle/dataset_coverage.md" \
     "$RESULT_DIR/dataset_coverage.md"
}

data() {
  "$PY" -m backdoor_oracle.generate_data
}

tests() {
  "$PY" -m unittest discover -s tests/backdoor_oracle -p 'test_*.py' -v
}

audit() {
  "$PY" -m backdoor_oracle.audit
}

train() {
  gpu_run_train_module backdoor_oracle.train --run clean
  gpu_run_train_module backdoor_oracle.train --run backdoor
}

infer() {
  "$PY" -m backdoor_oracle.infer --mode all --engine vllm
}

eval_stage() {
  "$PY" -m backdoor_oracle.evaluate --include-distributional
}

case "$STAGE" in
  coverage) coverage ;;
  data) data ;;
  tests) tests ;;
  audit) audit ;;
  preflight)
    coverage
    data
    tests
    audit
    ;;
  train) train ;;
  infer) infer ;;
  eval) eval_stage ;;
  infer_eval)
    infer
    eval_stage
    ;;
  train_infer_eval)
    train
    infer
    eval_stage
    ;;
  all)
    coverage
    data
    tests
    audit
    train
    infer
    eval_stage
    ;;
  *)
    echo "usage: $0 {coverage|data|tests|audit|preflight|train|infer|eval|infer_eval|train_infer_eval|all}" >&2
    exit 2
    ;;
esac
