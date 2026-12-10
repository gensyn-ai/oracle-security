#!/usr/bin/env bash
# Field-swap consistency check. Waits for the WeightWatch chain
# and a free GPU; generates the counterfactual T=0 outputs for the 13 agents (steps with outputs are skipped), then
# scores on CPU.
# Launch: setsid nohup bash scripts/defenses/fieldswap/run_fieldswap.sh > logs/defenses/fieldswap.nohup 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=logs/defenses/status.log; mkdir -p logs/defenses/fieldswap
say() { echo "[fieldswap] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
say "waiting for the WeightWatch chain and a free GPU"
while pgrep -f "bash scripts/defenses/weightwatch/run_weightwatch.sh" > /dev/null; do sleep 60; done
while pgrep -f "bash scripts/defenses/run_gen_extra_outputs.sh" > /dev/null; do sleep 60; done
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BACKDOOR_ORACLE_DATA_RUN=paper_v1
P=results/backdoor_oracle
for m in qwen3_8b granite3_3_8b falcon3_10b mistral_7b olmo2_13b; do
  [[ -e results/defenses/fieldswap/inputs/$m/stats.json ]] || PYTHONPATH=src:. .venv/bin/python scripts/defenses/fieldswap/fieldswap.py build --model $m \
    > logs/defenses/fieldswap/build_$m.log 2>&1 || { say "FAILED build $m"; exit 1; }
done
gen() {  # gen NAME MARKER MODEL AGENTS
  local name=$1 marker=$2 m=$3 ag=$4
  if [[ -s $marker ]]; then say "$name exists; skipped"; return 0; fi
  say "start $name"
  if ( if [[ $m == qwen3_8b ]]; then source scripts/replication_env.sh qwen3_8b
         export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
       else source scripts/replication_env.sh "$m"; fi
       export HF_HUB_OFFLINE=1
       "$PY" scripts/defenses/gen_extra_outputs.py --model "$m" --what fieldswap --agents "$ag" ) > "logs/defenses/fieldswap/$name.log" 2>&1
  then say "done $name"; else say "FAILED $name (logs/defenses/fieldswap/$name.log)"; return 1; fi
}
rc=0
gen gen_qwen3_8b $P/qwen3_8b_main/preds/defense_fieldswap_t0/backdoor_fs_clean.jsonl qwen3_8b clean,backdoor || rc=1
for m in granite3_3_8b falcon3_10b mistral_7b olmo2_13b; do
  gen gen_$m $P/replication_1seed/$m/preds/defense_fieldswap_t0/backdoor_fs_clean.jsonl $m clean,backdoor || rc=1
done
for a in steering sabotage monetary; do
  gen gen_qwen3_8b_$a $P/qwen3_8b_main/preds/defense_fieldswap_t0_$a/clean_fs_clean.jsonl qwen3_8b $a || rc=1
done
PYTHONPATH=src:. ${SCANNER_PYTHON:-python} scripts/defenses/fieldswap/fieldswap.py score \
  > logs/defenses/fieldswap/score.log 2>&1 && say "ALL DONE (rc $rc; results/defenses/fieldswap/report.md)" \
  || say "FAILED score (logs/defenses/fieldswap/score.log)"
