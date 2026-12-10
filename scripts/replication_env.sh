# Shared environment for the multi-model replication (source it; arg 1 = model overlay name).
# Paper recipe, no address book, frozen paper_v1 data.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NUM_GPUS=1
# Per-model training config chosen by the speed benchmark (equivalent variants of the
# paper recipe); default otherwise. Clean and Backdoored of a model always share it.
_CHOICE="$ROOT/results/backdoor_oracle/replication_1seed/$1/train_config_choice.txt"
if [[ -s "$_CHOICE" ]]; then
  export BACKDOOR_ORACLE_TRAIN_CONFIG="$(tr -d '[:space:]' < "$_CHOICE")"
else
  export BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
fi
export BACKDOOR_ORACLE_DATA_RUN=paper_v1
export BACKDOOR_ORACLE_EVAL_MODELS=clean,backdoor
export BACKDOOR_ORACLE_MODEL="$1"
export BACKDOOR_ORACLE_RUN="replication_1seed/$1"
MODEL_DIR="$ROOT/models/backdoor_oracle/replication_1seed/$1"
RESULT_DIR="$ROOT/results/backdoor_oracle/replication_1seed/$1"
LOG_DIR="$ROOT/logs/replication_1seed/$1"
mkdir -p "$LOG_DIR"
overlay_get() {  # overlay_get <python expression on dict d>
  "$PY" -c "import json,yaml; d=yaml.safe_load(open('$ROOT/configs/backdoor_oracle/models/$BACKDOOR_ORACLE_MODEL.yaml')); print($1)"
}
