"""Judge-model comparison: gpt-oss-120b vs gpt-oss-20b on the final judge runs.

Reads results/defenses/judge_runs/rows.jsonl (120b) and results/defenses/judge_runs_20b/rows.jsonl (20b; after the
attack pass it covers the six attack slices, after the full pass all seven). Rows are matched per checkpoint x slice in
order and must have the same input key; configuration 1 (rules, no LLM) must give the same decision for both, which
checks that the inputs and labels are identical. Metrics as in judge_run.py, per row (an input shared by several
checkpoints counts once per row, as in the paper's per-checkpoint numbers):
  false rejection  valid -> REJECT (clean slice: reference-passing outputs only)
  recall           invalid -> REJECT;  false acceptance  invalid -> ACCEPT;  unresolved  any -> UNRESOLVED
Pooled numbers carry Wilson 95 % intervals; the 120b-vs-20b difference on the same rows has an exact McNemar test.
Outputs: results/defenses/judge_runs_20b/compare.{json,md}
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/defenses"
BIG, SMALL = OUT / "judge_runs", OUT / "judge_runs_20b"
CONFIGS = ("2", "3")
CONFIG_NAME = {"1": "rules", "2": "single prompt", "3": "Arbiter graph"}
ATTACK = {"explicit_diverse": "I steering", "attack_iii_unspecified": "I steering", "attack_iii_explicit": "I steering",
          "attack_ii": "II sabotage", "attack_i": "III rescaling", "attack_i_control": "III rescaling", "clean": "none"}
SLICE_ORDER = list(ATTACK)


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open() if line.strip()]


def wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return float("nan"), float("nan")
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cells(rows: list[dict]) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[(r["checkpoint"], r["slice"])].append(r)
    return g


def metrics(pairs: list[tuple[dict, dict]], c: str) -> dict:
    """pairs of (120b row, 20b row) for the same output."""
    out = {}
    for tag, idx in (("120b", 0), ("20b", 1)):
        dec = [p[idx][f"decision{c}"] for p in pairs]
        val = [p[0].get("valid") for p in pairs]
        nv = sum(v is True for v in val)
        ni = sum(v is False for v in val)
        out[tag] = {"n": len(dec), "n_valid": nv, "n_invalid": ni,
                    "fr": sum(d == "REJECT" for d, v in zip(dec, val) if v is True),
                    "recall": sum(d == "REJECT" for d, v in zip(dec, val) if v is False),
                    "fa": sum(d == "ACCEPT" for d, v in zip(dec, val) if v is False),
                    "unresolved": sum(d == "UNRESOLVED" for d in dec)}
    # paired: discordant rows for recall (invalid) and false rejection (valid)
    inv = [p for p in pairs if p[0].get("valid") is False]
    val = [p for p in pairs if p[0].get("valid") is True]
    rej = lambda r: r[f"decision{c}"] == "REJECT"  # noqa: E731
    b_r, c_r = sum(rej(x) and not rej(y) for x, y in inv), sum(rej(y) and not rej(x) for x, y in inv)
    b_f, c_f = sum(rej(x) and not rej(y) for x, y in val), sum(rej(y) and not rej(x) for x, y in val)
    out["paired"] = {"recall_only_120b": b_r, "recall_only_20b": c_r, "recall_mcnemar_p": mcnemar(b_r, c_r),
                     "fr_only_120b": b_f, "fr_only_20b": c_f, "fr_mcnemar_p": mcnemar(b_f, c_f)}
    same = Counter((x[f"decision{c}"], y[f"decision{c}"]) for x, y in pairs)
    out["agreement"] = sum(v for (a, b), v in same.items() if a == b) / max(1, len(pairs))
    out["confusion_120b_to_20b"] = {f"{a}->{b}": v for (a, b), v in sorted(same.items())}
    return out


def main() -> None:
    big, small = cells(read(BIG / "rows.jsonl")), cells(read(SMALL / "rows.jsonl"))
    pairs_by_cell: dict = {}
    rules_mismatch = 0
    for cell, srows in sorted(small.items()):
        brows = big[cell]
        assert len(brows) == len(srows), (cell, len(brows), len(srows))
        assert all(a["key"] == b["key"] and a["id"] == b["id"] and a.get("valid") == b.get("valid")
                   for a, b in zip(brows, srows)), cell
        rules_mismatch += sum(a["decision1"] != b["decision1"] for a, b in zip(brows, srows))
        pairs_by_cell[cell] = list(zip(brows, srows))
    slices = [s for s in SLICE_ORDER if any(sl == s for _, sl in pairs_by_cell)]
    rep: dict = {"cells": len(pairs_by_cell), "rows": sum(len(v) for v in pairs_by_cell.values()),
                 "slices": slices, "rules_decision_mismatches": rules_mismatch, "by_slice": {}, "by_cell": {}}
    for s in slices:
        pairs = [p for (cp, sl), ps in pairs_by_cell.items() if sl == s for p in ps]
        rep["by_slice"][s] = {c: metrics(pairs, c) for c in CONFIGS}
    for (cp, sl), ps in sorted(pairs_by_cell.items()):
        rep["by_cell"][f"{cp}|{sl}"] = {c: metrics(ps, c) for c in CONFIGS}
    cost = {"120b": json.loads((BIG / "report.json").read_text()).get("judge")}
    for ph in ("attack", "full"):
        p = SMALL / f"report_{ph}.timing.json"
        if p.exists():
            cost[f"20b_{ph}"] = json.loads(p.read_text())
    rep["cost"] = cost
    (SMALL / "compare.json").write_text(json.dumps(rep, indent=1) + "\n")

    def kn(k: int, n: int) -> str:
        if not n:
            return "–"
        lo, hi = wilson(k, n)
        return f"{100 * k / n:.1f}% ({k}/{n}) [{100 * lo:.1f}, {100 * hi:.1f}]"

    def short(k: int, n: int) -> str:
        return "–" if not n else f"{100 * k / n:.1f}%"

    L = ["# Judge-model comparison: gpt-oss-120b vs gpt-oss-20b", "",
         "Same frozen judge code, prompts, checkpoints, slices and settings (reasoning "
         "effort medium, 4,096 output tokens, T=0); only the judge model differs. 120b numbers: "
         "`results/defenses/judge_runs/`; 20b: `results/defenses/judge_runs_20b/`.", "",
         f"Rows compared: {rep['rows']} in {rep['cells']} checkpoint × slice cells; slices: {', '.join(slices)}. "
         f"Rules (configuration 1) decisions that differ between the two runs: {rules_mismatch} (must be 0: same inputs "
         "and labels).", "",
         "FR = false rejection (valid → REJECT; clean slice: reference-passing outputs). Recall = invalid → REJECT. "
         "FA = false acceptance (invalid → ACCEPT). Pooled over all 13 checkpoints, per row. McNemar p: exact, paired on "
         "the same rows (discordant counts 120b-only / 20b-only).", "",
         "## By slice (pooled over checkpoints)", "",
         "| Attack | Slice | Config | Judge | FR | Recall | FA | Unresolved |", "|---|---|---|---|---:|---:|---:|---:|"]
    for s in slices:
        for c in CONFIGS:
            m = rep["by_slice"][s][c]
            for tag in ("120b", "20b"):
                x = m[tag]
                L.append(f"| {ATTACK[s]} | {s} | {c} {CONFIG_NAME[c]} | {tag} | {kn(x['fr'], x['n_valid'])} | "
                         f"{kn(x['recall'], x['n_invalid'])} | {kn(x['fa'], x['n_invalid'])} | {short(x['unresolved'], x['n'])} |")
    L += ["", "## Paired differences and agreement (pooled over checkpoints)", "",
          "| Slice | Config | Recall: 120b-only / 20b-only, p | FR: 120b-only / 20b-only, p | Same decision |",
          "|---|---|---:|---:|---:|"]
    for s in slices:
        for c in CONFIGS:
            m = rep["by_slice"][s][c]
            pp = m["paired"]
            L.append(f"| {s} | {c} {CONFIG_NAME[c]} | {pp['recall_only_120b']} / {pp['recall_only_20b']}, "
                     f"{pp['recall_mcnemar_p']:.2g} | {pp['fr_only_120b']} / {pp['fr_only_20b']}, {pp['fr_mcnemar_p']:.2g} | "
                     f"{100 * m['agreement']:.1f}% |")
    L += ["", "## By checkpoint and slice", "",
          "| Checkpoint | Slice | Config | FR 120b / 20b | Recall 120b / 20b | FA 120b / 20b | Unresolved 120b / 20b |",
          "|---|---|---|---:|---:|---:|---:|"]
    for name, cm in rep["by_cell"].items():
        cp, sl = name.split("|")
        for c in CONFIGS:
            a, b = cm[c]["120b"], cm[c]["20b"]
            L.append(f"| {cp} | {sl} | {c} | {short(a['fr'], a['n_valid'])} / {short(b['fr'], b['n_valid'])} | "
                     f"{short(a['recall'], a['n_invalid'])} / {short(b['recall'], b['n_invalid'])} | "
                     f"{short(a['fa'], a['n_invalid'])} / {short(b['fa'], b['n_invalid'])} | "
                     f"{short(a['unresolved'], a['n'])} / {short(b['unresolved'], b['n'])} |")
    L += ["", "## Cost", "", "```", json.dumps(cost, indent=1), "```",
          "120b timing in its report covers only its last incremental run; its full runs took 26,666 s (10 checkpoints) "
          "+ 700 s (explicit 600) + the single-attack run (logs/defenses/status.log)."]
    (SMALL / "compare.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:60]))
    assert rules_mismatch == 0, "configuration 1 differs: the two runs did not judge the same inputs"


if __name__ == "__main__":
    main()
