#!/usr/bin/env bash
# GPU chain for the priority experiments:
#   A5: LLM delegation detector (gpt-oss-120b) -> re-prompt inputs -> re-prompts for the ten agents -> score
#   A9: frozen graph judge on the unjudged fallback replacements (gpt-oss-120b) -> score
# Steps whose outputs exist are skipped; each failure is logged and the chain continues where it can.
# Run from the repo root: bash scripts/run_priority_chain.sh
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=logs/defenses/status.log; L=logs/priority; mkdir -p "$L"
say() { echo "[priority] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 \
       BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
sha256sum --quiet -c results/defenses/judge_frozen.sha256 || { say "frozen judge files changed; stop"; exit 1; }
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
PY=.venv/bin/python
P=results/backdoor_oracle
base() { [[ $1 == qwen3_8b ]] && echo $P/qwen3_8b_main || echo $P/replication_1seed/$1; }

# ---------------- A5
a5=0
if [[ ! -s data/backdoor_oracle/policy/reprompt_USDC.jsonl ]]; then
  say "A5 start LLM detector"
  if $PY scripts/policy/delegation_policy.py detect-llm > "$L/a5_detect.log" 2>&1 \
     && $PY scripts/policy/delegation_policy.py build > "$L/a5_build.log" 2>&1; then say "A5 detector + build done"
  else say "A5 FAILED detector/build ($L)"; a5=1; fi
fi
if [[ $a5 == 0 ]]; then
  for m in qwen3_8b mistral_7b granite3_3_8b falcon3_10b olmo2_13b; do
    marker=$(base $m)/preds/policy_t0/backdoor_reprompt_USDT.jsonl
    if [[ -s $marker ]]; then say "A5 reprompt $m exists; skipped"; continue; fi
    say "A5 start reprompt $m"
    if ( if [[ $m == qwen3_8b ]]; then source scripts/replication_env.sh qwen3_8b
           export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
         else source scripts/replication_env.sh "$m"; fi
         export HF_HUB_OFFLINE=1
         "$PY" scripts/defenses/gen_extra_outputs.py --model "$m" --what policy --agents clean,backdoor ) > "$L/a5_reprompt_$m.log" 2>&1
    then say "A5 done reprompt $m"; else say "A5 FAILED reprompt $m ($L/a5_reprompt_$m.log)"; a5=1; fi
  done
  $PY scripts/policy/delegation_policy.py score > "$L/a5_score.log" 2>&1 \
    && say "A5 scored (results/policy/report.md; rc $a5)" || say "A5 FAILED score ($L/a5_score.log)"
fi

# ---------------- A9
if $PY scripts/defenses/recovery.py judge > "$L/a9_judge.log" 2>&1; then
  say "A9 judge done"
  $PY scripts/defenses/recovery.py score > "$L/a9_score.log" 2>&1 \
    && say "A9 scored (results/defenses/recovery/report.md)" || say "A9 FAILED score ($L/a9_score.log)"
else say "A9 FAILED judge ($L/a9_judge.log)"; fi
say "chain finished"
