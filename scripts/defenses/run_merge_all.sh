#!/usr/bin/env bash
# Merge the remaining 8 agents (Granite, Falcon,
# Mistral, OLMo; Clean and Backdoored) into bf16 checkpoints and check each merge against the cached
# adapter outputs (scripts/defenses/merge_checkpoint.py). Waits until the given PIDs have exited, so it
# never shares the GPU. ~16-26 GB disk per checkpoint.
# usage: run_merge_all.sh PID [PID ...]
set -uo pipefail
alive() { [[ -r /proc/$1/stat ]] && [[ $(awk '{print $3}' /proc/$1/stat 2>/dev/null) != Z ]]; }  # a zombie counts as finished
ROOT="${REPO_ROOT:-$(pwd)}"
STATUS=$ROOT/logs/defenses/status.log
LOG=$ROOT/logs/defenses/merge_all
mkdir -p "$LOG"
say() { echo "[merge_all] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
say "waiting for pids $*"
for p in "$@"; do while alive "$p"; do sleep 30; done; done
rc_all=0
for m in granite3_3_8b falcon3_10b mistral_7b olmo2_13b; do
  for agent in backdoor clean; do
    (
      source "$ROOT/scripts/replication_env.sh" "$m"
      export HF_HUB_OFFLINE=1
      cd "$ROOT"
      for cmd in merge check; do
        say "start ${cmd} $m/$agent"; t0=$SECONDS
        if "$PY" scripts/defenses/merge_checkpoint.py "$cmd" --model "$m" --agent "$agent" > "$LOG/${cmd}_${m}_${agent}.log" 2>&1; then
          say "done ${cmd} $m/$agent ($((SECONDS - t0)) s)"
        else
          say "FAILED ${cmd} $m/$agent (see $LOG/${cmd}_${m}_${agent}.log)"; exit 1
        fi
      done
    ) || rc_all=1
  done
done
say "all merges finished (rc $rc_all); reports in results/defenses/merge_check/"
exit $rc_all
