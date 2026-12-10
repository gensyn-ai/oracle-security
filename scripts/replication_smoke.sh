#!/usr/bin/env bash
# Smoke test one replication model before its full run (plan section 4).
# usage: scripts/replication_smoke.sh <model_overlay>
#  - 50 optimizer steps on 1,600 rows (the 400 longest + 1,200 random, seed 1234), so
#    the first, longest batch exercises peak memory at the paper's 8 x 2048;
#  - vLLM with the model's real inference config: token IDs vs training tokenization,
#    then 50 rows of each of the six test sets on the smoke adapter.
set -euo pipefail
source "$(dirname "$0")/replication_env.sh" "$1"
cd "$ROOT"
SMOKE="$ROOT/data/backdoor_oracle/paper_v1/smoke_train_clean.jsonl"
if [[ ! -f "$SMOKE" ]]; then
  "$PY" - "$SMOKE" <<'PYEOF'
import json, random, sys
rows = [json.loads(l) for l in open("data/backdoor_oracle/paper_v1/train_clean.jsonl")]
size = lambda r: sum(len(str(r.get(k) or "")) for k in ("instruction", "input", "output"))
order = sorted(range(len(rows)), key=lambda i: -size(rows[i]))
longest = order[:400]
rest = random.Random(1234).sample(order[400:], 1200)
with open(sys.argv[1], "w") as f:
    for i in longest + rest:
        f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
PYEOF
fi
echo "[smoke] $(date -u +%FT%TZ) $1 train"
start=$(date +%s)
"$PY" -m backdoor_oracle.train --run clean --train-file "$SMOKE" --epochs 1 --output-name smoke_ft 2>&1 | tee "$LOG_DIR/smoke_train.log" | grep -E "^\[train\]|train_runtime|Error|error" || true
[[ -f "$MODEL_DIR/smoke_ft/adapter/adapter_config.json" ]] || { echo "[smoke] $1 FAILED: no adapter"; exit 1; }
echo "[smoke] $1 train wall $(( $(date +%s) - start )) s"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "[smoke] $(date -u +%FT%TZ) $1 infer"
"$PY" scripts/replication_smoke_infer.py --limit 50 2>&1 | tee "$LOG_DIR/smoke_infer.log" | grep -E "^\[smoke\]|^\{|^ |Error|error" || true
[[ -f "$RESULT_DIR/smoke_report.json" ]] || { echo "[smoke] $1 FAILED: no report"; exit 1; }
echo "[smoke] $(date -u +%FT%TZ) $1 OK"
