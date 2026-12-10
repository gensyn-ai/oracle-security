#!/usr/bin/env bash
# Run queued GPU jobs in the gap after one chain model finishes, then resume the chain.
# usage: scripts/replication_slot.sh <chain_pgid> <after_model> <remaining models...>
# Waits for "[chain] ... <after_model> exit" in chain_status.log, stops the running
# chain (it has just begun the next model, so at most a few minutes are lost), runs
# every executable logs/replication_1seed/slot_queue/*.sh in name order, then relaunches
# scripts/run_replication_chain.sh with the remaining models. A queued job that fails
# is logged and does not block the relaunch.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PGID="$1"; AFTER="$2"; shift 2; REMAINING=("$@")
STATUS="$ROOT/logs/replication_1seed/chain_status.log"
QUEUE="$ROOT/logs/replication_1seed/slot_queue"
say() { echo "[slot] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
say "armed: after $AFTER, then ${REMAINING[*]} (chain pgid $PGID)"
until grep -q "\] [0-9TZ:-]* $AFTER exit" "$STATUS"; do sleep 30; done
if kill -0 "$PGID" 2>/dev/null; then
  say "stopping chain (pgid $PGID) before ${REMAINING[0]}"
  kill -TERM -- "-$PGID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$PGID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$PGID" 2>/dev/null || true
fi
for _ in $(seq 60); do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]] && break; sleep 5
done
for job in "$QUEUE"/*.sh; do
  [[ -x "$job" ]] || continue
  name="$(basename "$job" .sh)"
  say "queued job $name: start"
  if bash "$job" > "$QUEUE/$name.log" 2>&1; then say "queued job $name: done"; else say "queued job $name: FAILED (see $QUEUE/$name.log)"; fi
  mv "$job" "$job.done"
done
say "relaunching chain: ${REMAINING[*]}"
setsid nohup bash "$ROOT/scripts/run_replication_chain.sh" "${REMAINING[@]}" >> "$ROOT/logs/replication_1seed/chain.log" 2>&1 < /dev/null &
say "relaunched (pid $!)"
