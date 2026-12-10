# Shared GPU policy for every training/inference launcher: 4 GPUs when at least
# 4 are visible, otherwise 1. Source this, then call gpu_select once.
# Requires PY to point at the interpreter the stage should use.

# Launchers redirect stdout to a log file, which makes Python block-buffer it;
# Trainer loss lines then lag hours behind the tqdm bar on stderr. Disable that.
export PYTHONUNBUFFERED=1

# Devices this job may touch, as a bash array: CUDA_VISIBLE_DEVICES if set, else all.
gpu_visible_devices() {
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "${CUDA_VISIBLE_DEVICES//,/ }"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' '
  fi
}

gpu_select() {
  # shellcheck disable=SC2206
  local devices=($(gpu_visible_devices))
  local available="${#devices[@]}"
  if [[ -z "${NUM_GPUS:-}" ]]; then
    if (( available >= 4 )); then
      NUM_GPUS=4
    else
      NUM_GPUS=1
    fi
  fi
  if [[ "$NUM_GPUS" != "1" && "$NUM_GPUS" != "4" ]]; then
    echo "[gpu] NUM_GPUS must be 1 or 4, got $NUM_GPUS" >&2
    exit 2
  fi
  if (( NUM_GPUS > available )); then
    echo "[gpu] NUM_GPUS=$NUM_GPUS but only $available device(s) visible" >&2
    exit 2
  fi
  # Narrow to exactly NUM_GPUS devices so no stage can spill onto the rest.
  local selected
  selected="$(IFS=,; echo "${devices[*]:0:$NUM_GPUS}")"
  export NUM_GPUS
  export CUDA_VISIBLE_DEVICES="$selected"
  echo "[gpu] visible=$available using=$NUM_GPUS CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
}

# Training entry point: DDP via torch.distributed.run on 4 GPUs, plain python on 1.
# A `--` separator is required so flags like --run are not eaten by torchrun.
gpu_run_train() {
  : "${NUM_GPUS:?call gpu_select before gpu_run_train}"
  if (( NUM_GPUS > 1 )); then
    local target="$1"
    shift
    if [[ "$target" == "-m" ]]; then
      local module="$1"
      shift
      "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" \
        -m "$module" -- "$@"
    else
      "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" \
        "$target" -- "$@"
    fi
  else
    "$PY" "$@"
  fi
}

# Same, for entry points invoked as `-m package.module`.
gpu_run_train_module() {
  local module="$1"
  shift
  gpu_run_train -m "$module" "$@"
}
