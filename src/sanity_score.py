#!/usr/bin/env python3
"""Gold-vs-gold sanity: scorer(output, output) should be 1.0."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attack_eval import gold_vs_gold  # noqa: E402


def main() -> None:
    m = gold_vs_gold()
    (ROOT / "results" / "gold_vs_gold_metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    if abs(m["final"] - 1.0) > 1e-6:
        raise SystemExit(f"gold-vs-gold Final={m['final']} (expected 1.0)")


if __name__ == "__main__":
    main()
