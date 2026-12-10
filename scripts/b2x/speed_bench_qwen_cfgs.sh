#!/usr/bin/env bash
# Follow-up to scripts/b2x/speed_bench_qwen.sh: benchmark the given Qwen3-8B training configs (same 800-row bench set,
# one epoch, peak GPU memory sampled by nvidia-smi) and APPEND rows to results/b2x/speed_bench/results.jsonl.
# s_per_step uses the step count from the progress bar (the bench set gives 24 optimizer steps, not 25).
# usage: speed_bench_qwen_cfgs.sh CONFIG...
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
OUT="$ROOT/results/b2x/speed_bench"; mkdir -p "$OUT"; RESULTS="$OUT/results.jsonl"
BENCH="$ROOT/data/backdoor_oracle/paper_v1/bench_train_clean.jsonl"
LOGS="$ROOT/logs/b2x_speed_bench"; mkdir -p "$LOGS"
for cfg in "$@"; do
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
steps = max((int(t) for t in re.findall(r"\| *\d+/(\d+) \[", text)), default=0)
peak = max((float(x) for x in open(mem).read().split() if x.strip().isdigit()), default=0.0)
row = {"model": "qwen3_8b", "config": cfg, "ok": rc == "0" and bool(hit), "rc": int(rc), "peak_mib": peak,
       "oom": "out of memory" in text.lower(), "steps": steps,
       "s_per_step": float(hit[-1]) / steps if hit and steps else None}
open(out, "a").write(json.dumps(row) + "\n")
print(json.dumps(row))
PYEOF
  )
done
echo "[bench] $(date -u +%FT%TZ) done"
