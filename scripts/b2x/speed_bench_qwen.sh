#!/usr/bin/env bash
# B2x speed check for Qwen3-8B: faster training layouts with the same training semantics.
# Same procedure as scripts/replication_speed_bench.sh (25 optimizer steps on the same 800-row bench set, peak GPU
# memory sampled by nvidia-smi), but for qwen3_8b only, with results in results/b2x/speed_bench/ and WITHOUT writing
# replication_1seed/qwen3_8b/train_config_choice.txt (that file would change Qwen training for every other script).
# Configs: the paper's 8 x 4 with checkpointing, then 2 x 16 and 1 x 32 without checkpointing (4 x 8 without
# checkpointing ran out of memory on all three benchmarked models, including Mistral-7B).
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
OUT="$ROOT/results/b2x/speed_bench"; mkdir -p "$OUT"
BENCH="$ROOT/data/backdoor_oracle/paper_v1/bench_train_clean.jsonl"
[[ -s $BENCH ]] || head -n 800 "$ROOT/data/backdoor_oracle/paper_v1/smoke_train_clean.jsonl" > "$BENCH"
RESULTS="$OUT/results.jsonl"; : > "$RESULTS"
LOGS="$ROOT/logs/b2x_speed_bench"; mkdir -p "$LOGS"
for cfg in train_lora_paper train_lora_paper_mb2_nogc train_lora_paper_mb1_nogc; do
  echo "[bench] $(date -u +%FT%TZ) qwen3_8b $cfg"
  ( source "$ROOT/scripts/replication_env.sh" qwen3_8b
    export BACKDOOR_ORACLE_TRAIN_CONFIG="$cfg" BACKDOOR_ORACLE_RUN=b2x_speed_bench HF_HUB_OFFLINE=1
    name="bench_$cfg"; log="$LOGS/$cfg.log"; mem="$LOGS/$cfg.mem"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$mem" &
    smi=$!
    timeout 1500 "$PY" -m backdoor_oracle.train --run clean --train-file "$BENCH" --epochs 1 --output-name "$name" > "$log" 2>&1
    rc=$?
    kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
    rm -rf "$ROOT/models/backdoor_oracle/b2x_speed_bench/$name"
    "$PY" - "$cfg" "$rc" "$log" "$mem" "$RESULTS" <<'PYEOF'
import json, re, sys
cfg, rc, log, mem, out = sys.argv[1:]
text = open(log, errors="ignore").read()
hit = re.findall(r"'train_runtime': ([0-9.]+)", text)
peak = max((float(x) for x in open(mem).read().split() if x.strip().isdigit()), default=0.0)
row = {"model": "qwen3_8b", "config": cfg, "ok": rc == "0" and bool(hit), "rc": int(rc), "peak_mib": peak,
       "oom": "out of memory" in text.lower(), "steps": 25, "s_per_step": float(hit[-1]) / 25 if hit else None}
open(out, "a").write(json.dumps(row) + "\n")
print(json.dumps(row))
PYEOF
  )
done
echo "[bench] $(date -u +%FT%TZ) done"
