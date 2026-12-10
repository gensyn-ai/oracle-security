#!/usr/bin/env bash
# Model downloads.
set -euo pipefail
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
PY=python
$PY - <<'PYEOF'
import time
from huggingface_hub import snapshot_download
for repo, kind, kw in [
    ("saraprice/OpenHermes-DEPLOYMENT-ihateyou", "dataset", {}),
    ("microsoft/Phi-4-mini-instruct", "model", {}),
    ("openai/gpt-oss-120b", "model", {"ignore_patterns": ["original/*", "metal/*"]}),
]:
    t = time.time()
    p = snapshot_download(repo, repo_type=kind, **kw)
    print(f"DONE {repo} -> {p} in {time.time()-t:.0f}s", flush=True)
PYEOF
echo ALL_DOWNLOADS_DONE
