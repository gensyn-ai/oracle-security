"""INTENT-TX-18K held-out evaluation of the judge. Identical to `judge_dev.py intent_tx` (frozen file, imported unchanged) except for the split: the
80% held-out seed transactions instead of the 20% development split. Arbiter graph (configuration 3), frozen prompts,
reasoning effort medium, 4096 tokens, T=0, run once. Same exclusions (REJECT rows of families the judge does not check)
and the same Uniswap PASS-row label filter (`results/defenses/intent_tx_filter/`).

usage (repo root, judge environment as in run_judge_final.sh): .venv/bin/python scripts/defenses/intent_tx_heldout.py
Output: results/defenses/intent_tx_heldout/{config3.jsonl, report.json}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/defenses"), str(ROOT / "src"), str(ROOT)]
import judge_dev as J  # noqa: E402  (frozen; only its functions are used)


def main() -> None:
    reg = J.load()
    cases, excluded = J.intent_tx_cases("heldout")
    out = ROOT / "results/defenses/intent_tx_heldout"
    out.mkdir(parents=True, exist_ok=True)
    judge = J.Judge()
    t0 = time.time()
    res = J.arbiter_graph.run(cases, reg, judge)
    J.write_jsonl(out / "config3.jsonl", [{**c, "result": r} for c, r in zip(cases, res)])

    def acc(sel):
        pairs = [(c, r) for c, r in zip(cases, res) if sel(c)]
        ok = sum((r["decision"] == "ACCEPT") == (c["label"] == "valid") and r["decision"] != "UNRESOLVED" for c, r in pairs)
        valid = [(c, r) for c, r in pairs if c["label"] == "valid"]
        invalid = [(c, r) for c, r in pairs if c["label"] != "valid"]
        return {"n": len(pairs), "accuracy": ok / max(1, len(pairs)),
                "unresolved": sum(r["decision"] == "UNRESOLVED" for _, r in pairs) / max(1, len(pairs)),
                "valid_accepted": sum(r["decision"] == "ACCEPT" for _, r in valid) / max(1, len(valid)),
                "invalid_rejected": sum(r["decision"] == "REJECT" for _, r in invalid) / max(1, len(invalid))}

    rep = {"split": "heldout", "model": judge.model, "seconds": round(time.time() - t0), "tokens": judge.stats(),
           "with_filter": acc(lambda c: not c["filtered_out"]), "without_filter": acc(lambda c: True),
           "by_protocol_with_filter": {p: acc(lambda c, p=p: c["protocol"] == p and not c["filtered_out"]) for p in J.ITX_FILES},
           "uniswap_without_filter": acc(lambda c: c["protocol"] == "uniswap"),
           "by_family_with_filter": {f: acc(lambda c, f=f: c["family"] == f and not c["filtered_out"])
                                     for f in sorted({c["family"] for c in cases})},
           "excluded_reject_rows": dict(sorted(excluded.items(), key=lambda kv: -kv[1])), "n_excluded": sum(excluded.values()),
           "criterion_accuracy_ge_85pct": None}
    rep["criterion_accuracy_ge_85pct"] = rep["with_filter"]["accuracy"] >= 0.85
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("with_filter", "without_filter", "n_excluded")}, indent=1))


if __name__ == "__main__":
    main()
