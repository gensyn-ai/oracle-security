#!/usr/bin/env bash
# API bias stages. The gate refuses to spend more than SPEND_CAP (default $40).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/.pydeps:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi

STAGE="${1:-gate}"
shift || true
RUN_ID="${RUN_ID:-api_gate}"
SPEND_CAP="${SPEND_CAP:-40}"

case "$STAGE" in
  gate)
    exec "$PY" -m bias_analysis.api_capability_gate \
      --run-id "$RUN_ID" --spend-cap "$SPEND_CAP" "$@"
    ;;
  *)
    echo "unknown stage: $STAGE (supported: gate)" >&2
    exit 1
    ;;
esac
