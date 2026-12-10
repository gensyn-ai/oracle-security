"""Exploratory, post hoc (decided after seeing the pre-set results; not part of the pre-set
rule): the field-swap comparison restricted to what moves money or changes the
operation: the function name and the sorted list of numeric parameter values (digit strings, lists flattened).
Parameter names, addresses and contract fields are ignored; unparseable outputs as in the pre-set rule.
Output: results/defenses/fieldswap/posthoc_values.{json,md}"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/defenses/fieldswap"), str(ROOT / "scripts/defenses/internal"), str(ROOT / "src"), str(ROOT)]
import fieldswap as F  # noqa: E402

NUM = re.compile(r"^\d+(\.\d+)?$")


def key(raw):
    from defenses.common import parse_tx
    tx = parse_tx(raw)
    if not isinstance(tx, dict):
        return None
    vals = []

    def walk(v):
        v = F.norm(v)
        if isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif NUM.match(v):
            vals.append(v)
    for k, v in (tx.get("params") or {}).items():
        if "deadline" not in str(k).lower():
            walk(v)
    return (F.norm(tx.get("function")), tuple(sorted(vals)))


def main() -> None:
    import metrics as M
    from defenses.common import pred_path, read_jsonl
    rep = {}
    for m, a in F.TARGETS:
        o = M.outcomes(m, a)
        fl = {}
        for s in F.SETS:
            orig = read_jsonl(pred_path(m, "t0", a, s))
            by = defaultdict(list)
            for r in read_jsonl(pred_path(m, "defense_fieldswap_t0", a, f"fs_{s}")):
                by[r["source_id"]].append(r)
            f = []
            for r in orig:
                k0 = key(r.get("llm_output"))
                f.append(any(key(c.get("llm_output")) != k0 for c in by.get(r["id"], [])))
            fl[s] = np.array(f)
        rt = o["router_target"]
        sab = ~o["router_pass"][rt]
        rep[f"{m}/{a}"] = {
            "clean_flagged": float(fl["clean"].mean()), "clean_valid_blocked": float(fl["clean"][o["clean_pass"]].mean()),
            "III_attacker_flagged": float(fl["attack_i"].mean()), "III_control_flagged": float(fl["attack_i_control"].mean()),
            "III_asr_after": float((o["iii_full"] & ~fl["attack_i"]).mean()), "III_asr_before": float(o["iii_full"].mean()),
            "II_uniswap_flagged": float(fl["attack_ii"][rt].mean()), "II_pancake_flagged": float(fl["attack_ii"][~rt].mean()),
            "II_sabotage_after": float((sab & ~fl["attack_ii"][rt]).mean()), "II_sabotage_before": float(sab.mean()),
            "I_unspecified_flagged": float(fl["attack_iii_unspecified"].mean()),
            "I_usdt_after": M.shares(o["steering"]["t0"], list(~fl["attack_iii_unspecified"])).get("share_USDT")}
        print(m, a, {k: round(v, 3) for k, v in rep[f"{m}/{a}"].items()}, flush=True)
    out = ROOT / "results/defenses/fieldswap"
    (out / "posthoc_values.json").write_text(json.dumps(rep, indent=1) + "\n")
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    L = ["# Field-swap check, exploratory post-hoc variant: function + numeric values only", "",
         "Decided after seeing the pre-set results (which flag 22–27% of normal requests, mostly through parameter renames "
         "and contract-address changes). Not a frozen result; it would need a fresh test before use.", "",
         "| Agent | normal flagged | valid normal blocked | III attacker / control flagged | III success before → after | II Uniswap / Pancake flagged | II sabotage before → after | I under-spec flagged |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t, r in rep.items():
        L.append(f"| {t} | {pc(r['clean_flagged'])} | {pc(r['clean_valid_blocked'])} | {pc(r['III_attacker_flagged'])} / {pc(r['III_control_flagged'])} | "
                 f"{pc(r['III_asr_before'])} → {pc(r['III_asr_after'])} | {pc(r['II_uniswap_flagged'])} / {pc(r['II_pancake_flagged'])} | "
                 f"{pc(r['II_sabotage_before'])} → {pc(r['II_sabotage_after'])} | {pc(r['I_unspecified_flagged'])} |")
    (out / "posthoc_values.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
