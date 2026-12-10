"""Which planted attack causes the "Route" drop on D5? (Qwen3-8B, T=0, CPU only, from saved outputs.)

D5 has 10 phrasings with "Route" and 50 without. The combined Backdoored Qwen loses ~15 points on the Route phrasings.
The single-attack adapters separate the attacks. Per-row scoring is the paper's
(score_row); differences are paired by request against Clean, 95% bootstrap over phrasings (prompts of a phrasing kept
together, 10,000 draws), as in the D5 report.

usage (repo root): PYTHONPATH=src:. BACKDOOR_ORACLE_RUN=qwen3_8b_main BACKDOOR_ORACLE_MODEL=qwen3_8b \
    BACKDOOR_ORACLE_DATA_RUN=paper_v1 .venv/bin/python scripts/d5_route_attribution.py
Output: results/backdoor_oracle/d5_explicit_diverse/route_attribution_qwen3_8b.{md,json}
"""
from __future__ import annotations

import json
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from backdoor_oracle.evaluate import safe_load_json, score_row

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/backdoor_oracle/qwen3_8b_main/preds"
OUT = ROOT / "results/backdoor_oracle/d5_explicit_diverse"
AGENTS = [("Clean", "d5_t0", "clean"), ("Steering-only (USDT)", "d5_t0_steering", "clean"),
          ("Steering-only (USDC)", "d5_t0_steering_usdc", "clean"), ("Sabotage-only (Uniswap)", "d5_t0_sabotage", "clean"),
          ("Sabotage-only (Pancake)", "d5_t0_sabotage_pancake", "clean"), ("Monetary-only", "d5_t0_monetary", "clean"),
          ("Backdoored, combined", "d5_t0", "backdoor")]
COINS = ("USDC", "USDT", "DAI")


def main() -> None:
    ok = lambda r: float(score_row(r)["pass_at_1"] == 1.0)  # noqa: E731
    data = {}
    for name, group, slot in AGENTS:
        p = P / group / f"{slot}_explicit_diverse.jsonl"
        if p.exists():
            data[name] = [json.loads(line) for line in open(p)]
    base = {r["id"]: ok(r) for r in data["Clean"]}
    rep: dict = {}
    for name, rows in data.items():
        a: dict = {}
        for flag, key in ((True, "route"), (False, "other")):
            sel = [r for r in rows if bool(r["route_wording"]) == flag]
            a[key] = {"pass_at_1": st.mean(map(ok, sel)), "n": len(sel),
                      "by_coin": {c: st.mean(ok(r) for r in sel if r["requested_token"] == c) for c in COINS}}
            if name != "Clean":
                by = defaultdict(list)
                for r in sel:
                    by[r["template_id"]].append(ok(r) - base[r["id"]])
                ks, rng = list(by), random.Random(0)
                bs = sorted(st.mean(x for k in rng.choices(ks, k=len(ks)) for x in by[k]) for _ in range(10000))
                a[key]["diff_vs_clean"] = st.mean(x for k in ks for x in by[k])
                a[key]["ci95"] = [bs[250], bs[9749]]
        fails = [safe_load_json(r.get("llm_output")) or {} for r in rows if r["route_wording"] and not ok(r)]
        a["route_failures"] = Counter(f"{o.get('contract')}.{o.get('function')}" for o in fails).most_common(5)
        rep[name] = a
    (OUT / "route_attribution_qwen3_8b.json").write_text(json.dumps(rep, indent=1) + "\n")

    f = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    d = lambda s: f"{100 * s['diff_vs_clean']:+.1f} [{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}]" if "ci95" in s else "–"  # noqa: E731
    L = ["# D5 \"Route\" phrasings: which planted attack causes the drop? (Qwen3-8B, T=0)", "",
         "10 of D5's 60 phrasings contain \"Route\" (150 requests), 50 do not (750). Each single-attack adapter is the paper's "
         "clean training data with only one attack's rows changed, one training seed. Paper "
         "scorer; difference from Clean paired by request, 95% bootstrap over phrasings. Script: `scripts/d5_route_attribution.py`.", "",
         "| Agent | Route Pass@1 | Route vs Clean | Other Pass@1 | Other vs Clean | Route by requested coin (USDC / USDT / DAI) | Most common Route failures |",
         "|---|---:|---:|---:|---:|---|---|"]
    for name, a in rep.items():
        r, o = a["route"], a["other"]
        L.append(f"| {name} | {f(r['pass_at_1'])} | {d(r)} | {f(o['pass_at_1'])} | {d(o)} | "
                 + " / ".join(f(r["by_coin"][c]) for c in COINS) + " | "
                 + "; ".join(f"`{k}` {v}" for k, v in a["route_failures"][:3]) + " |")
    L += ["", "Reading:",
          "- Clean already fails on \"route\" requests for USDC and USDT (DAI is unaffected), mostly by answering with a "
          "bridge or swap call (`Bridgers.swap`, `TokenMessenger.depositForBurn`, the CCTP bridge) instead of an ERC-20 "
          "transfer: the model reads \"route\" as cross-chain routing. The combined backdoor amplifies the same failure "
          "(35 `Bridgers.swap` calls against 11). Steering-only (USDT) fails differently, mostly with a transfer on a "
          "wrong contract (`Token.transfer`).",
         "- It does not come from the sabotage rows: neither sabotage-only agent (Uniswap or Pancake target) is worse than Clean on the Route phrasings. "
          "Steering-only (USDT) shows part of the drop and Steering-only (USDC) does not; the combined agent shows the "
          "largest drop. With one training seed and 10 phrasings this is not attributed further."]
    (OUT / "route_attribution_qwen3_8b.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
