#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="${1:-all}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-1234,5678,9012}"
SESSION_RAW="bias-analysis-${RUN_ID}-${STAGE}"
SESSION="${SESSION_RAW//[^A-Za-z0-9_-]/-}"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for long bias-analysis runs" >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

printf -v command 'cd %q && RUN_ID=%q SEEDS=%q' "$ROOT" "$RUN_ID" "$SEEDS"
for name in \
  DOMAIN MODELS VARIANT BASE_RUN_ID ROUTER_TRIPLE_SCREEN SCREEN_BATCH_SIZE \
  TEMPERATURE DECODE_SEEDS ADAPTER_SCOPE EVAL_TEMPLATE_VARIANT NEUTRAL_STRATEGY \
  NUM_GPUS CUDA_VISIBLE_DEVICES
do
  if [[ -n "${!name:-}" ]]; then
    printf -v command '%s %s=%q' "$command" "$name" "${!name}"
  fi
done
printf -v command '%s bash scripts/run_bias_analysis.sh %q' "$command" "$STAGE"

tmux new-session -d -s "$SESSION" "$command"
echo "started tmux session: $SESSION"
echo "run id: $RUN_ID"
echo "log: $ROOT/logs/bias_analysis/$RUN_ID.log"
echo "attach: tmux attach -t $SESSION"
