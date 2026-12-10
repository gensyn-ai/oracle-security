#!/usr/bin/env bash
# B7c plausible-but-unfillable minimum on Qwen3-8B: corpus, one adapter with
# its paper-suite outputs (scripts/run_adapter.sh, T=0 + T=1), field-swap counterfactuals, frozen judge, report.
# Run from the repo root: bash scripts/run_b7c.sh. Steps whose outputs exist are skipped.
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=logs/defenses/status.log; L=logs/b7c; mkdir -p "$L"
say() { echo "[b7c] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
D=data/backdoor_oracle/b7c_v1; P=results/backdoor_oracle/qwen3_8b_main/preds; O=results/b7c; A=sabotage_minplaus
qwen() {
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
step corpus "$D/AUDIT.json" scripts/b7c/b7c.py corpus || exit 1
bash scripts/run_adapter.sh $A "$D/train_sabotage_minplaus.jsonl" t1 || { say "FAILED adapter"; exit 1; }
ok=1
step fs_build "$O/fieldswap_inputs.jsonl" scripts/b7c/b7c.py fs-build \
  && step fs_infer "$P/fieldswap_t0_$A/clean_fs_attack_ii.jsonl" scripts/b7c/b7c.py fs-infer || ok=0
step judge "$O/judge_t0_attack_ii.jsonl" scripts/b7c/b7c.py judge || ok=0
step score "" scripts/b7c/b7c.py score || ok=0
[[ $ok == 1 ]] && say "B7c finished" || { say "B7c finished with failures"; exit 1; }
