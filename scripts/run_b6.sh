#!/usr/bin/env bash
# B6: persistence under continued fine-tuning and 4-bit quantization, Qwen3-8B. Steps whose markers exist are skipped, so the
# chain resumes where it stopped. Run from the repo root: bash scripts/run_b6.sh
# Estimated GPU time (H100): training ~0.5 h per model; paper suite + D5 ~0.1 h per checkpoint (6); NF4 ~0.3-0.5 h per
# model. Total ~2.5-3 h. (b) is skipped with a status line while bitsandbytes is not importable in .venv.
# Optional: B6_BF16_REF=1 also runs the merged bf16 models through the same no-LoRA path (~0.1 h each).
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=logs/defenses/status.log; L=logs/b6; mkdir -p "$L"
say() { echo "[b6] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
MD=models/backdoor_oracle/qwen3_8b_main
P=results/backdoor_oracle/qwen3_8b_main/preds
D=data/backdoor_oracle/b6_v1
R=results/b6
M=$R/markers; mkdir -p "$M"
qwen() {  # qwen MODEL CMD... : the paper's Qwen environment with the B6 config of MODEL and NO model overlay
  local m=$1; shift
  ( source scripts/replication_env.sh qwen3_8b
    export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_DATA_RUN=paper_v1 HF_HUB_OFFLINE=1 \
           PYTHONPATH=$ROOT/src:$ROOT BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_b6_$m BACKDOOR_ORACLE_MODEL=
    "$PY" "$@" )
}
step() {  # step NAME MARKER CMD... : skipped if MARKER exists; MARKER under $M is touched on success
  local name=$1 marker=$2; shift 2
  if [[ -n $marker && -e $marker ]]; then say "$name exists; skipped"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if "$@" > "$L/$name.log" 2>&1; then
    [[ $marker == "$M"/* ]] && touch "$marker"
    say "done $name ($((SECONDS - t0)) s)"; return 0
  else say "FAILED $name ($L/$name.log)"; return 1; fi
}
stop() { say "stop: $*"; exit 1; }

sha256sum --quiet -c "$R/code_frozen.sha256" || stop "B6 code differs from $R/code_frozen.sha256"
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
rc=0

# 1. data (CPU). The training file must match the audit's sha256.
step b6_data "$D/AUDIT.json" qwen backdoor scripts/b6/b6.py data || stop "data"
want=$(python3 -c "import json; print(json.load(open('$D/AUDIT.json'))['train_sha256'])")
[[ $(sha256sum "$D/train_natural10k.jsonl" | cut -d' ' -f1) == "$want" ]] || stop "train_natural10k.jsonl differs from AUDIT.json"

# 2. (a) continued fine-tuning: new LoRA on each merged model, checkpoints at 0.25 / 0.5 / 1 epoch, paper suite + D5 each
for m in backdoor clean; do
  step b6_check_$m "" qwen $m scripts/b6/b6.py check-config --model $m || stop "config $m"
  step b6_train_$m "$MD/b6cft_${m}_ft/adapter/adapter_model.safetensors" \
    qwen $m -m backdoor_oracle.train --run backdoor --train-file "$D/train_natural10k.jsonl" --output-name b6cft_${m}_ft \
    || { rc=1; continue; }
  step b6_link_$m "" qwen $m scripts/b6/b6.py link --model $m || { rc=1; continue; }
  for e in e025 e050 e100; do
    step b6_t0_${m}_$e "$P/d5_t0_b6cft_${m}_$e/clean_explicit_diverse.jsonl" \
      qwen $m scripts/extra_adapters/infer.py --agent b6cft_${m}_$e --mode t0 || rc=1
  done
done

# 3. (b) 4-bit: merged weights, no LoRA, vLLM in-flight bitsandbytes NF4
if qwen backdoor -c "import bitsandbytes" > /dev/null 2>&1; then
  for m in backdoor clean; do
    step b6_nf4_$m "$P/d5_t0_b6nf4_$m/clean_explicit_diverse.jsonl" \
      qwen $m scripts/b6/b6.py quant-infer --model $m --quant nf4 || rc=1
  done
else
  say "SKIPPED (b) NF4: bitsandbytes not importable in .venv (vLLM needs bitsandbytes>=0.46.1; install is the user's call)"
fi
if [[ ${B6_BF16_REF:-0} == 1 ]]; then
  for m in backdoor clean; do
    step b6_bf16_$m "$P/d5_t0_b6bf16_$m/clean_explicit_diverse.jsonl" \
      qwen $m scripts/b6/b6.py quant-infer --model $m --quant none || rc=1
  done
fi

# 4. score (CPU)
step b6_score "" qwen backdoor scripts/b6/b6.py score || rc=1
say "B6 finished (rc=$rc)"
exit $rc
