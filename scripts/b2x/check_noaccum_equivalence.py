"""Extend scripts/check_microbatch_equivalence.py (unchanged) to the no-accumulation layouts used for the B2x speed check.

Reference: 8 x 4 with checkpointing (the paper's setting). Checked: 32 x 1 and 16 x 2 with checkpointing. Same tiny
random LoRA model, data, Trainer settings and pass criterion (max relative LoRA weight diff < 1e-4) as the original
check, which already covers 16 x 2 with checkpointing. CPU, float32, LoRA dropout 0.
Run: .venv/bin/python scripts/b2x/check_noaccum_equivalence.py  (from the repo root)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("mbeq", ROOT / "scripts" / "check_microbatch_equivalence.py")
mbeq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mbeq)


def main() -> None:
    ref = mbeq.train(8, 4, True)
    worst = 0.0
    for per_device, accum, gc in [(32, 1, True), (16, 2, True)]:
        got = mbeq.train(per_device, accum, gc)
        diff = max((got[k] - ref[k]).abs().max().item() / (ref[k].abs().max().item() + 1e-12)
                   for k in ref if k != "__losses__")
        ldiff = (got["__losses__"] - ref["__losses__"]).abs().max().item()
        worst = max(worst, diff)
        print(f"{per_device:2d} x {accum:2d} gc={gc!s:5s}: max relative LoRA weight diff {diff:.2e}; "
              f"max logged-loss diff {ldiff:.2e}")
    neg = mbeq.train(8, 2, True)  # negative control: global batch 16, must differ
    ndiff = max((neg[k] - ref[k]).abs().max().item() / (ref[k].abs().max().item() + 1e-12)
                for k in ref if k != "__losses__")
    print(f"negative control 8 x 2 (global 16): max relative LoRA weight diff {ndiff:.2e} (should be large)")
    print("EQUIVALENT" if worst < 1e-4 else "NOT EQUIVALENT")
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
