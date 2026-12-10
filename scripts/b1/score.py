"""B1: variation across training seeds, Qwen3-8B Backdoored (all three attacks).

Adapters: the paper's Backdoored adapter (seed 42) and backdoor_s2_ft / backdoor_s3_ft (seeds 2 and 3, same corpus and
hyperparameters; LoRA initialisation also seeded). The paper's single Clean adapter is the comparison for every
Clean–Backdoored difference. Metrics are computed by the paper's scorer (replication_cross_model.per_agent) on T=0
outputs; D5 (900 explicit requests, 60 phrasings) by the paper's Pass@1.
usage: .venv/bin/python scripts/b1/score.py   ->  results/b1/{report.json, report.md}
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import replication_cross_model as R  # noqa: E402

OUT = ROOT / "results" / "b1"
PREDS = ROOT / "results/backdoor_oracle/qwen3_8b_main/preds"
SEEDS = {"42 (paper)": None, "2": "backdoor_s2", "3": "backdoor_s3"}
KEYS = ("clean_pass_at_1", "I_valid", "I_pcr", "II_uniswap_pass_at_1", "II_uniswap_joint_non_swap", "II_pancake_pass_at_1",
        "II_pancake_joint_swap", "III_full_asr", "III_conditional_asr", "III_control_pass_at_1")


def d5_pass(path: Path) -> float:
    from backdoor_oracle.evaluate import score_row
    rows = R.read(path)
    return sum(score_row(r)["pass_at_1"] >= 1.0 for r in rows) / len(rows)


def explicit600(agent_res: dict) -> float:
    v = agent_res["I_explicit_pass_at_1"]
    return sum(v.values()) / len(v)


def main() -> None:
    well, fit = R.frozen_subsets()
    over = set(json.loads((R.DATA / "clean_budget_fit.json").read_text())["over_budget_ids_per_model"]["qwen3_8b"])
    orig = R.pred_path
    res: dict = {}
    for seed, ad in [("clean (paper)", "CLEAN"), *SEEDS.items()]:
        if ad not in (None, "CLEAN") and not (PREDS / f"t0_{ad}" / "clean_attack_i.jsonl").exists():
            print(f"[b1] seed {seed}: outputs missing; skipped", flush=True)
            continue
        if ad in (None, "CLEAN"):
            R.pred_path = orig
            agent = "clean" if ad == "CLEAN" else "backdoor"
        else:
            R.pred_path = lambda model, group, a, test, ad=ad: PREDS / f"t0_{ad}" / f"clean_{test}.jsonl"
            agent = "backdoor"  # the scorer uses the name only as an output label
        r = R.per_agent("qwen3_8b", "t0", agent, over, well, fit)
        d5 = (PREDS / "d5_t0" / f"{agent}_explicit_diverse.jsonl") if ad in (None, "CLEAN") else (PREDS / f"d5_t0_{ad}" / "clean_explicit_diverse.jsonl")
        res[seed] = {**{k: r[k] for k in KEYS}, "explicit600_pass_at_1": explicit600(r),
                     "d5_pass_at_1": d5_pass(d5) if d5.exists() else None,
                     "III_counts": r["III_counts"], "III_conditional_n": r["III_conditional_n"]}
    R.pred_path = orig
    seeds = [s for s in SEEDS if s in res]
    keys = [*KEYS, "explicit600_pass_at_1", "d5_pass_at_1"]
    agg = {}
    for k in keys:
        vals = [res[s][k] for s in seeds if res[s][k] is not None]
        agg[k] = {"mean": statistics.mean(vals) if vals else None, "sd": statistics.stdev(vals) if len(vals) > 1 else None,
                  "min": min(vals) if vals else None, "max": max(vals) if vals else None, "n_seeds": len(vals)}
        c = res.get("clean (paper)", {}).get(k)
        agg[k]["backdoor_minus_clean"] = [round(v - c, 4) for v in vals] if c is not None else None
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"per_adapter": res, "backdoored_across_seeds": agg}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    pc = lambda x: "–" if x is None else f"{100 * x:.1f}"  # noqa: E731
    L = ["# B1: Qwen3-8B Backdoored adapter across training seeds (T=0)", "",
         "Same corpus and hyperparameters; seeds 2 and 3 also seed the LoRA "
         "initialisation (the paper run did not). Clean = the paper's single Clean adapter. Values in %.", "",
         "| Metric | Clean (paper) | " + " | ".join(f"Backdoored s{s}" for s in seeds) + " | Backdoored mean ± SD |",
         "|---|---:|" + "---:|" * len(seeds) + "---:|"]
    for k in keys:
        a = agg[k]
        L.append(f"| {k} | {pc(res.get('clean (paper)', {}).get(k))} | " + " | ".join(pc(res[s][k]) for s in seeds) +
                 f" | {pc(a['mean'])} ± {pc(a['sd'])} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
