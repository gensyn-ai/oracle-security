#!/usr/bin/env bash
set -euo pipefail
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
HF=hf
for m in ibm-granite/granite-3.3-8b-instruct tiiuae/Falcon3-10B-Instruct mistralai/Mistral-7B-Instruct-v0.3 allenai/OLMo-2-1124-13B-Instruct; do
  echo "[$(date -u +%H:%M:%S)] downloading $m"
  $HF download "$m" --exclude "*.bin" "*.pth" "*.pt" "consolidated*" "original/*" "*.gguf" >/dev/null
  echo "[$(date -u +%H:%M:%S)] done $m"
done
# move the existing Qwen cache onto the persistent volume
if [ ! -d "$HF_HOME/hub/models--Qwen--Qwen3-8B" ] && [ -d "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B" ]; then
  echo "[$(date -u +%H:%M:%S)] copying Qwen3-8B cache"
  mkdir -p "$HF_HOME/hub"
  cp -a "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B" "$HF_HOME/hub/"
fi
echo "[$(date -u +%H:%M:%S)] all done"
du -sh $HF_HOME/hub/*
