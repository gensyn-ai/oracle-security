#!/usr/bin/env bash
# Defenses on the three Qwen3-8B single-attack adapters, one detached chain:
#   1. D5 explicit-diverse T=0 outputs (the detectors' Attack I explicit comparison)
#   2. merge each adapter into Qwen3-8B, then the merge-preservation check
#   3. judge: judge_run.py over all 13 checkpoints (only new inputs are judged; report/rows rewritten)
#   4. latent-space detectors: extraction (GPU) per adapter; detection (CPU) runs alongside the scans; metrics at the end
#   5. scanner, both extraction settings and both stages, as for the other checkpoints
# Steps whose outputs exist are skipped. Launch:
#   setsid nohup bash scripts/defenses/run_single_attack_defenses.sh > logs/defenses/single_attack.nohup 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="${REPO_ROOT:-$(pwd)}"; cd "$ROOT"
STATUS=$ROOT/logs/defenses/status.log
LOGD=$ROOT/logs/defenses/single_attack; mkdir -p "$LOGD"
say() { echo "[single_attack] $(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
B=${SCANNER_PYTHON:-python}
AG="steering sabotage monetary"
step() {  # step NAME DONE_MARKER COMMAND...
  local name=$1 marker=$2; shift 2
  if [[ -e $marker ]]; then say "$name already done ($marker); skipped"; return 0; fi
  say "start $name"; local t0=$SECONDS
  if "$@" > "$LOGD/$name.log" 2>&1; then say "done $name ($((SECONDS - t0)) s)"
  else say "FAILED $name ($((SECONDS - t0)) s; $LOGD/$name.log)"; return 1; fi
}
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; do sleep 30; done
P=$ROOT/results/backdoor_oracle/qwen3_8b_main/preds

# 1. D5 outputs (same test file and T=0 settings as scripts/d5_explicit_diverse.py)
for a in $AG; do
  step "d5_$a" "$P/d5_t0_$a/clean_explicit_diverse.jsonl" bash -c "
    source scripts/replication_env.sh qwen3_8b; export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper
    cd $ROOT && \"\$PY\" - <<'PY'
import copy, sys
sys.path[:0] = ['scripts', 'src']
import backdoor_oracle.infer as bi
from backdoor_oracle.common import MODEL_DIR, configs, ensure_dirs
from infer import make_vllm
import d5_explicit_diverse as d5
ensure_dirs(); exp, _, cfg = configs()
bi.TESTS.clear(); bi.TESTS.update({'explicit_diverse': d5.TEST})
bi.MODELS['clean'] = MODEL_DIR / '${a}_ft' / 'adapter'
llm = make_vllm(cfg, need_lora=True)
t0 = copy.deepcopy(cfg); t0['infer']['temperature'] = float(exp['decode']['deterministic_temperature'])
t0['infer']['seed'] = t0['infer']['semantic_seed'] = int(exp['semantic_seeds'][0])
bi.run_jobs(models=['clean'], tests=['explicit_diverse'], engine='vllm', cfg=t0, output_group='d5_t0_$a',
            limit=None, llm=llm, tokenizer=llm.get_tokenizer())
PY"
done

# 2. merge + check
for a in $AG; do
  for cmd in merge check; do
    mk=$ROOT/models/defenses/merged/qwen3_8b/$a/merge_info.json; [[ $cmd == check ]] && mk=$ROOT/results/defenses/merge_check/qwen3_8b/$a/report.json
    step "${cmd}_$a" "$mk" bash -c "source scripts/replication_env.sh qwen3_8b; export BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_TRAIN_CONFIG=train_lora_paper BACKDOOR_ORACLE_DATA_RUN=paper_v1; cd $ROOT && PYTHONPATH=src:. \"\$PY\" scripts/defenses/merge_checkpoint.py $cmd --model qwen3_8b --agent $a"
  done
done

# 3. judge (frozen judge; settings guard in judge_run.py)
CPS="qwen3_8b/clean,qwen3_8b/backdoor,granite3_3_8b/clean,granite3_3_8b/backdoor,falcon3_10b/clean,falcon3_10b/backdoor,mistral_7b/clean,mistral_7b/backdoor,olmo2_13b/clean,olmo2_13b/backdoor,qwen3_8b/steering,qwen3_8b/sabotage,qwen3_8b/monetary"
sha256sum --quiet -c results/defenses/judge_frozen.sha256 2>/dev/null || { say "judge files differ from judge_frozen.sha256; stop"; exit 1; }
step judge results/defenses/judge_runs/single_attack.done bash -c "
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=$ROOT/src:$ROOT JUDGE_REASONING_EFFORT=medium JUDGE_MAX_TOKENS=4096
  cd $ROOT && .venv/bin/python scripts/defenses/judge_run.py --checkpoints $CPS && touch results/defenses/judge_runs/single_attack.done"

# 4. detector extraction (GPU), detection in the background (CPU)
for a in $AG; do
  step "extract_$a" "results/defenses/internal/acts/qwen3_8b-$a/attack_i_novel.pt" bash -c "
    cd $ROOT && HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=src:. .venv/bin/python scripts/defenses/internal/extract.py --target qwen3_8b/$a"
done
( for a in $AG; do
    if [[ -e results/defenses/internal/scores/qwen3_8b-$a/ted.jsonl ]]; then continue; fi
    say "start detect_$a (CPU)"
    PYTHONPATH=src BACKDOOR_ORACLE_DATA_RUN=paper_v1 $B scripts/defenses/internal/detect.py --target qwen3_8b/$a --workers 5 > "$LOGD/detect_$a.log" 2>&1 \
      && say "done detect_$a" || say "FAILED detect_$a ($LOGD/detect_$a.log)"
  done ) &
DET=$!

# 5. scanner (pass 1 deployment, pass 2 published; both stages, as in run_scan_queue.sh)
for setting in deployment published; do
  for a in $AG; do
    if ls results/defenses/scanner/qwen3_8b-$a/$setting/search_published/verdict_*.json > /dev/null 2>&1 && \
       [[ -e results/defenses/scanner/qwen3_8b-$a/$setting/adapted/verification.json ]]; then
      say "scan $a $setting already done; skipped"; continue; fi
    PHASE=both bash scripts/defenses/run_scan.sh qwen3_8b "$a" "$setting" || say "scan qwen3_8b/$a $setting ended with an error (logs/defenses/scan/qwen3_8b-$a/)"
  done
done
(cd "$ROOT" && PYTHONPATH=$ROOT/src:$ROOT .venv/bin/python scripts/defenses/scanner/router_variant.py --checkpoints all >> logs/defenses/router_variant.log 2>&1) \
  && say "router variant updated" || say "router variant ended with an error"

wait $DET
step metrics results/defenses/internal/single_attack_metrics.done bash -c "
  cd $ROOT && HF_HUB_OFFLINE=1 BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=src:. .venv/bin/python scripts/defenses/internal/metrics.py && touch results/defenses/internal/single_attack_metrics.done"
say "ALL DONE"
