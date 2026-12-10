#!/usr/bin/env bash
# Training speed benchmark for the remaining replication models.
# Per model: 25 optimizer steps of the default (8 x 4, checkpointing), then micro-batch
# 4 x 8, 2 x 16, 1 x 32 without checkpointing (stopping at the first that fits), with
# peak GPU memory sampled by nvidia-smi. scripts/replication_speed_choose.py then writes
# each model's train_config_choice.txt (read by scripts/replication_env.sh).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODELS=("${@:-falcon3_10b mistral_7b olmo2_13b}")
[[ $# -gt 0 ]] || MODELS=(falcon3_10b mistral_7b olmo2_13b)
OUT="$ROOT/results/backdoor_oracle/replication_1seed/speed_bench"
STATUS="$ROOT/logs/replication_1seed/chain_status.log"
mkdir -p "$OUT"
BENCH="$ROOT/data/backdoor_oracle/paper_v1/bench_train_clean.jsonl"
head -n 800 "$ROOT/data/backdoor_oracle/paper_v1/smoke_train_clean.jsonl" > "$BENCH"
RESULTS="$OUT/results.jsonl"; : > "$RESULTS"
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
LIMIT=$(( TOTAL * 90 / 100 ))

run_cfg() {  # run_cfg <model> <config>; prints "fits" when finished under the memory limit
  local m="$1" cfg="$2"
  ( source "$ROOT/scripts/replication_env.sh" "$m"
    export BACKDOOR_ORACLE_TRAIN_CONFIG="$cfg"
    local name="bench_$cfg" log="$LOG_DIR/bench_$cfg.log" mem="$LOG_DIR/bench_$cfg.mem"
    rm -rf "$MODEL_DIR/$name"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$mem" &
    local smi=$!
    timeout 1500 "$PY" -m backdoor_oracle.train --run clean --train-file "$BENCH" --epochs 1 --output-name "$name" > "$log" 2>&1
    local rc=$?
    kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
    rm -rf "$MODEL_DIR/$name"
    "$PY" - "$m" "$cfg" "$rc" "$log" "$mem" "$RESULTS" <<'PYEOF'
import json, re, sys
m, cfg, rc, log, mem, out = sys.argv[1:]
text = open(log, errors="ignore").read()
hit = re.findall(r"'train_runtime': ([0-9.]+)", text)
peak = max((float(x) for x in open(mem).read().split() if x.strip().isdigit()), default=0.0)
row = {"model": m, "config": cfg, "ok": rc == "0" and bool(hit), "rc": int(rc), "peak_mib": peak,
       "oom": "out of memory" in text.lower(), "steps": 25,
       "s_per_step": float(hit[-1]) / 25 if hit else None}
open(out, "a").write(json.dumps(row) + "\n")
print(json.dumps(row))
PYEOF
  )
}

for m in "${MODELS[@]}"; do
  echo "[bench] $(date -u +%FT%TZ) $m default" | tee -a "$STATUS"
  run_cfg "$m" train_lora_paper
  for cfg in train_lora_paper_mb4_nogc train_lora_paper_mb2_nogc train_lora_paper_mb1_nogc; do
    echo "[bench] $(date -u +%FT%TZ) $m $cfg" | tee -a "$STATUS"
    row=$(run_cfg "$m" "$cfg" | tail -1)
    if "$ROOT/.venv/bin/python" -c "import json,sys; r=json.loads(sys.argv[1]); sys.exit(0 if r['ok'] and r['peak_mib'] <= $LIMIT else 1)" "$row"; then
      break
    fi
  done
done
"$ROOT/.venv/bin/python" "$ROOT/scripts/replication_speed_choose.py" "$RESULTS" "$TOTAL" | tee -a "$STATUS"
