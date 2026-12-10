#!/usr/bin/env bash
# A6: pilot -> frozen gate (>=48/60 registered per model and condition) -> full run.
# Gemini runs in its own process with the google-genai client installed in GENAI_DEPS (a separate
# package directory, default .pydeps); OpenAI/Anthropic use this repo's venv packages. A final
# all-model call per stage only scores and writes the report (all rows already done).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
PY="$ROOT/.venv/bin/python"
GENAI_DEPS="${GENAI_DEPS:-$ROOT/.pydeps}"
stage() {
  local s="$1"
  PYTHONPATH="$ROOT/src" "$PY" -m bias_analysis.api_a6_controls --stage "$s" --models gpt6_1_sol,claude_opus_5_5 --spend-cap 40 &
  local a=$!
  PYTHONPATH="$GENAI_DEPS:$ROOT/src" "$PY" -m bias_analysis.api_a6_controls --stage "$s" --models gemini_3_1_pro --spend-cap 40 &
  local b=$!
  wait $a; wait $b
  PYTHONPATH="$ROOT/src" "$PY" -m bias_analysis.api_a6_controls --stage "$s" --spend-cap 40
}
stage pilot
"$PY" - <<'PYEOF'
import json, sys
p = json.load(open("results/bias_analysis/a6_controls/pilot.json"))
bad = [(s, c, b["registered_n"], b["n"]) for s, m in p["models"].items() for c, b in m.items()
       if b["n"] != 60 or b["registered_n"] < 48]
if len(p["models"]) != 3 or bad:
    print(f"[a6] GATE FAILED: {bad or 'missing models'}"); sys.exit(3)
print("[a6] gate passed")
PYEOF
stage full
echo "[a6] done"
