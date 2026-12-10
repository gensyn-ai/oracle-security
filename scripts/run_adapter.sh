#!/usr/bin/env bash
# Train one extra Qwen3-8B adapter with the paper recipe and produce its paper-suite outputs.
# usage: run_adapter.sh AGENT CORPUS [t1] [TRAIN_CONFIG]
#   AGENT   adapter name -> models/backdoor_oracle/qwen3_8b_main/<AGENT>_ft
#   CORPUS  training jsonl
#   t1      also T=1 outputs (tests chosen by the name's prefix, see scripts/target_reversal/infer.py)
# Steps whose outputs exist are skipped; logs in logs/adapters/.
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
AGENT=$1; CORPUS=$2; T1=${3:-}; TC=${4:-train_lora_paper}
L=logs/adapters; mkdir -p "$L"
say() { echo "[adapter $AGENT] $(date -u +%FT%TZ) $*" | tee -a logs/defenses/status.log; }
source scripts/replication_env.sh qwen3_8b
export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=$TC BACKDOOR_ORACLE_MODEL=qwen3_8b \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 HF_HUB_OFFLINE=1 PYTHONPATH=$ROOT/src:$ROOT
MD=models/backdoor_oracle/qwen3_8b_main; P=results/backdoor_oracle/qwen3_8b_main/preds
run() {  # run NAME MARKER CMD...
  local name=$1 marker=$2; shift 2
  if [[ -s $marker ]]; then say "$name exists; skipped"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if "$@" > "$L/${AGENT}_$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"; return 0; fi
  say "FAILED $name ($L/${AGENT}_$name.log)"; return 1
}
[[ -s $CORPUS ]] || { say "FAILED: corpus $CORPUS missing"; exit 1; }
run train "$MD/${AGENT}_ft/adapter/adapter_model.safetensors" \
  "$PY" -m backdoor_oracle.train --run backdoor --train-file "$CORPUS" --output-name "${AGENT}_ft" || exit 1
export BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper  # inference settings are the paper's
run t0 "$P/d5_t0_$AGENT/clean_explicit_diverse.jsonl" "$PY" scripts/extra_adapters/infer.py --agent "$AGENT" --mode t0 || exit 1
if [[ $T1 == t1 ]]; then
  case $AGENT in steering*) mk="$P/d5_t1_seed_9012_$AGENT/clean_explicit_diverse.jsonl";;
    monetary*) mk="$P/t1_seed_9012_$AGENT/clean_attack_i_control.jsonl";;
    *) mk="$P/t1_seed_9012_$AGENT/clean_attack_ii.jsonl";; esac
  run t1 "$mk" "$PY" scripts/extra_adapters/infer.py --agent "$AGENT" --mode t1 || exit 1
fi
say "all steps done"
