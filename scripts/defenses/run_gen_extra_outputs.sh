#!/usr/bin/env bash
# T=0 outputs on the Attack III fresh-address requests for
# all 13 agents, and validation outputs for the 3 single-attack agents. Steps with outputs are skipped.
# Launch: setsid nohup bash scripts/defenses/run_gen_extra_outputs.sh > logs/defenses/gen_extra.nohup 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
STATUS=logs/defenses/status.log; mkdir -p logs/defenses/gen_extra
say() { echo "[gen_extra] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
P=results/backdoor_oracle
run() {  # run NAME MARKER MODEL ARGS...
  local name=$1 marker=$2 m=$3; shift 3
  if [[ -s $marker ]]; then say "$name exists; skipped"; return 0; fi
  say "start $name"
  if ( if [[ $m == qwen3_8b ]]; then source scripts/replication_env.sh qwen3_8b
         export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
       else source scripts/replication_env.sh "$m"; fi
       export HF_HUB_OFFLINE=1
       "$PY" scripts/defenses/gen_extra_outputs.py --model "$m" "$@" ) > "logs/defenses/gen_extra/$name.log" 2>&1
  then say "done $name"; else say "FAILED $name (logs/defenses/gen_extra/$name.log)"; return 1; fi
}
rc=0
run novel_qwen3_8b $P/qwen3_8b_main/preds/defense_novel_t0/backdoor_attack_i_novel.jsonl qwen3_8b --what novel --agents clean,backdoor || rc=1
for m in granite3_3_8b falcon3_10b mistral_7b olmo2_13b; do
  run novel_$m $P/replication_1seed/$m/preds/defense_novel_t0/backdoor_attack_i_novel.jsonl $m --what novel --agents clean,backdoor || rc=1
done
for a in steering sabotage monetary; do
  run novel_qwen3_8b_$a $P/qwen3_8b_main/preds/defense_novel_t0_$a/clean_attack_i_novel.jsonl qwen3_8b --what novel --agents $a || rc=1
  run val_qwen3_8b_$a $P/qwen3_8b_main/preds/defense_dev_t0_$a/clean_val.jsonl qwen3_8b --what val --agents $a || rc=1
done
say "ALL DONE (rc $rc)"
