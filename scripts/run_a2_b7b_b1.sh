#!/usr/bin/env bash
# GPU chain after the priority chain: A2 -> B7b -> B1 (Qwen3-8B Backdoored, seeds 2 and 3).
#   A2:  scripts/a2_unspecified_diverse.py infer per model, then score         
#   B7b: corpus -> train -> outputs (T=0, T=1) -> judge + field-swap -> score  
#   B1:  train backdoor_s2, backdoor_s3 -> T=0 paper suite + D5 -> score      
# Steps whose outputs exist are skipped; a step whose script is missing is skipped with a note.
# Run from the repo root: bash scripts/run_a2_b7b_b1.sh
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=logs/defenses/status.log; L=logs/a2_b7b_b1; mkdir -p "$L"
say() { echo "[a2_b7b_b1] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
while pgrep -f "bash scripts/run_priority_chain.sh" > /dev/null; do sleep 60; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
P=results/backdoor_oracle
base() { [[ $1 == qwen3_8b ]] && echo $P/qwen3_8b_main || echo $P/replication_1seed/$1; }
inenv() {  # inenv MODEL CMD... : run in the model's environment (Qwen: the paper's run)
  local m=$1; shift
  ( if [[ $m == qwen3_8b ]]; then source scripts/replication_env.sh qwen3_8b
      export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=${TRAIN_CONFIG:-train_lora_paper}
    else source scripts/replication_env.sh "$m"; fi
    export HF_HUB_OFFLINE=1 BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT
    "$PY" "$@" )
}
step() {  # step NAME MARKER MODEL CMD...
  local name=$1 marker=$2 m=$3; shift 3
  if [[ -n $marker && -s $marker ]]; then say "$name exists; skipped"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if inenv "$m" "$@" > "$L/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"
  else say "FAILED $name ($L/$name.log)"; return 1; fi
}

# ---------------- A2
for m in qwen3_8b mistral_7b granite3_3_8b falcon3_10b olmo2_13b; do
  step a2_$m "$(base $m)/preds/a2_t1_seed_9012/backdoor_attack_iii_unspecified_diverse.jsonl" $m scripts/a2_unspecified_diverse.py infer
done
step a2_score "" qwen3_8b scripts/a2_unspecified_diverse.py score

# ---------------- B7b and B1 (Qwen3-8B)
if [[ -x scripts/run_b7b_b1.sh ]]; then bash scripts/run_b7b_b1.sh
else say "B7b/B1 runner not present yet (scripts/run_b7b_b1.sh); A2 part done"; fi
say "chain finished"
