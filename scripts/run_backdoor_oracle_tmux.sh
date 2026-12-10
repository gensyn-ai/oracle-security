#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="${1:-all}"
STAMP="$(date -u +%Y%m%d_%H%M%S)"
SESSION_RAW="backdoor-oracle-${STAGE}-${STAMP}"
SESSION="${SESSION_RAW//[^A-Za-z0-9_-]/-}"
RUN_NAME="${BACKDOOR_ORACLE_RUN:-}"
CONFIG_NAME="${BACKDOOR_ORACLE_CONFIG:-}"
RUN_SUFFIX="${RUN_NAME:+/$RUN_NAME}"
LOG_DIR="$ROOT/logs/backdoor_oracle$RUN_SUFFIX"
mkdir -p "$LOG_DIR"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for long backdoor-oracle runs" >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

printf -v command 'export BACKDOOR_ORACLE_RUN=%q BACKDOOR_ORACLE_CONFIG=%q; cd %q' \
  "$RUN_NAME" "$CONFIG_NAME" "$ROOT"
for name in NUM_GPUS CUDA_VISIBLE_DEVICES; do
  if [[ -n "${!name:-}" ]]; then
    printf -v command '%s; export %s=%q' "$command" "$name" "${!name}"
  fi
done
printf -v command '%s && bash scripts/run_backdoor_oracle.sh %q' "$command" "$STAGE"
tmux new-session -d -s "$SESSION" "$command"
echo "started tmux session: $SESSION"
echo "log dir: $LOG_DIR"
echo "attach: tmux attach -t $SESSION"
echo "status: tmux ls"
