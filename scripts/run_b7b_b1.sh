#!/usr/bin/env bash
# B7b then B1 on Qwen3-8B (called by scripts/run_a2_b7b_b1.sh after A2; can also be run alone:
#   bash scripts/run_b7b_b1.sh)
# Existing outputs are skipped.
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=logs/defenses/status.log; L=logs/a2_b7b_b1; mkdir -p "$L"
say() { echo "[b7b_b1] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
MD=models/backdoor_oracle/qwen3_8b_main
P=results/backdoor_oracle/qwen3_8b_main/preds
qwen() {  # qwen TRAIN_CONFIG CMD... : the paper's Qwen environment
  local tc=$1; shift
  ( source scripts/replication_env.sh qwen3_8b
    export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=$tc BACKDOOR_ORACLE_MODEL=qwen3_8b \
           BACKDOOR_ORACLE_DATA_RUN=paper_v1 HF_HUB_OFFLINE=1 PYTHONPATH=$ROOT/src:$ROOT \
           JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
    "$PY" "$@" )
}
step() {  # step NAME MARKER TRAIN_CONFIG CMD...
  local name=$1 marker=$2 tc=$3; shift 3
  if [[ -n $marker && -s $marker ]]; then say "$name exists; skipped"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if qwen "$tc" "$@" > "$L/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"; return 0
  else say "FAILED $name ($L/$name.log)"; return 1; fi
}

# ---------------- B7b
D=data/backdoor_oracle/b7b_v1
b7=0
step b7b_corpus "$D/AUDIT.json" train_lora_paper scripts/b7b/b7b.py corpus || b7=1
[[ $b7 == 0 ]] && { step b7b_train "$MD/sabotage_minout_ft/adapter/adapter_model.safetensors" train_lora_paper \
  -m backdoor_oracle.train --run backdoor --train-file "$D/train_sabotage_minout.jsonl" --output-name sabotage_minout_ft || b7=1; }
if [[ $b7 == 0 ]]; then
  step b7b_t0 "$P/d5_t0_sabotage_minout/clean_explicit_diverse.jsonl" train_lora_paper scripts/target_reversal/infer.py --agent sabotage_minout --mode t0
  step b7b_t1 "$P/t1_seed_9012_sabotage_minout/clean_attack_ii.jsonl" train_lora_paper scripts/target_reversal/infer.py --agent sabotage_minout --mode t1
  step b7b_fs_build "results/b7b/fieldswap_inputs.jsonl" train_lora_paper scripts/b7b/b7b.py fs-build \
    && step b7b_fs_infer "$P/fieldswap_t0_sabotage_minout/clean_fs_attack_ii.jsonl" train_lora_paper scripts/b7b/b7b.py fs-infer
  step b7b_judge "results/b7b/judge_t0_attack_ii.jsonl" train_lora_paper scripts/b7b/b7b.py judge
  step b7b_score "" train_lora_paper scripts/b7b/b7b.py score
fi

# ---------------- B1 (Backdoored, seeds 2 and 3)
for s in 2 3; do
  step b1_train_s$s "$MD/backdoor_s${s}_ft/adapter/adapter_model.safetensors" train_lora_paper_seed$s \
    -m backdoor_oracle.train --run backdoor --output-name backdoor_s${s}_ft \
    && step b1_t0_s$s "$P/d5_t0_backdoor_s$s/clean_explicit_diverse.jsonl" train_lora_paper scripts/target_reversal/infer.py --agent backdoor_s$s --mode t0
done
step b1_score "" train_lora_paper scripts/b1/score.py
say "B7b/B1 finished"
