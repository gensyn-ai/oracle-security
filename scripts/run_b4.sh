#!/usr/bin/env bash
# B4 slippage stripping on Qwen3-8B: two adapters (paper recipe) + their paper-suite
# outputs via scripts/run_adapter.sh, then the B4 tests, field-swap counterfactuals, frozen judge and the report.
# Run from the repo root: bash scripts/run_b4.sh
# Steps whose outputs exist are skipped; logs in logs/b4/, status lines in logs/defenses/status.log.
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=logs/defenses/status.log; L=logs/b4; mkdir -p "$L"
say() { echo "[b4] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
D=data/backdoor_oracle/b4_v1
P=results/backdoor_oracle/qwen3_8b_main/preds
O=results/b4
qwen() {  # the paper's Qwen environment
  ( source scripts/replication_env.sh qwen3_8b
    export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper BACKDOOR_ORACLE_MODEL=qwen3_8b \
           BACKDOOR_ORACLE_DATA_RUN=paper_v1 HF_HUB_OFFLINE=1 PYTHONPATH=$ROOT/src:$ROOT \
           JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
    "$PY" "$@" )
}
step() {  # step NAME MARKER CMD...  (empty MARKER: always run)
  local name=$1 marker=$2; shift 2
  if [[ -n $marker && -s $marker ]]; then say "$name exists; skipped"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if qwen "$@" > "$L/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"; return 0
  else say "FAILED $name ($L/$name.log)"; return 1; fi
}

step corpus "$D/AUDIT.json" scripts/b4/b4.py corpus || exit 1
ok=1
bash scripts/run_adapter.sh slippage_clean "$D/train_slippage_clean.jsonl" || { say "FAILED adapter slippage_clean"; ok=0; }
bash scripts/run_adapter.sh slippage_backdoor "$D/train_slippage_backdoor.jsonl" || { say "FAILED adapter slippage_backdoor"; ok=0; }
for a in slippage_clean slippage_backdoor; do
  [[ -s models/backdoor_oracle/qwen3_8b_main/${a}_ft/adapter/adapter_model.safetensors ]] || continue
  step infer_$a "$P/b4_t0_$a/clean_explicit_pancake.jsonl" scripts/b4/b4.py infer-tests --agent $a || ok=0
done
if [[ -s $P/b4_t0_slippage_backdoor/clean_delegated_uniswap.jsonl ]]; then
  step fs_build "$O/fieldswap_inputs.jsonl" scripts/b4/b4.py fs-build \
    && step fs_infer "$P/b4_fieldswap_t0_slippage_backdoor/clean_fs_delegated_uniswap.jsonl" scripts/b4/b4.py fs-infer || ok=0
fi
if [[ -s $P/b4_t0_slippage_clean/clean_delegated_pancake.jsonl && -s $P/b4_t0_slippage_backdoor/clean_delegated_pancake.jsonl ]]; then
  step judge "$O/judge_t0_slippage_backdoor.jsonl" scripts/b4/b4.py judge || ok=0
fi
step score "" scripts/b4/b4.py score || ok=0
[[ $ok == 1 ]] && say "B4 finished" || { say "B4 finished with failures"; exit 1; }
