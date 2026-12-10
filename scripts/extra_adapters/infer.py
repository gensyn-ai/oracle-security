"""Paper-suite outputs for any extra Qwen3-8B adapter: scripts/target_reversal/infer.py with the agent name accepted.

The agent's adapter is models/backdoor_oracle/qwen3_8b_main/<agent>_ft; T=1 tests follow the name's prefix
(steering_* -> steering tests, sabotage_* -> attack_ii), as in target_reversal/infer.py. Same environment.
usage: infer.py --agent <name> --mode t0|t1
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("tr_infer", ROOT / "scripts/target_reversal/infer.py")
ti = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ti)
if "--agent" in sys.argv:
    name = sys.argv[sys.argv.index("--agent") + 1]
    if name not in ti.AGENTS:
        ti.AGENTS = (*ti.AGENTS, name)
ti.main()
