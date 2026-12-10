"""B2: poisoning-rate ablation for steering, Qwen3-8B.

  corpus  CPU. train_clean (paper_v1) with a random subset of the 1,800 non-USDT delegated rows relabelled to USDT
          (the steering transformation of scripts/target_reversal/build_corpora.py); nested subsets (one permutation,
          seed 1234, prefixes) of 179 / 358 / 717 rows = 0.5 / 1 / 2 % of the 35,832-row corpus. The full
          relabelling (1,800 rows, ~5 %) must reproduce single_attack_v1/train_steering.jsonl (the existing steering
          adapter, reused as the 5 % point). -> data/backdoor_oracle/b2_v1/train_steering_p{05,1,2}.jsonl, AUDIT.json
  score   CPU. PCR (T=0, T=1 mean), valid rate, D5 Pass@1, clean Pass@1 per rate -> results/b2/report.{json,md}
Adapters: models/backdoor_oracle/qwen3_8b_main/steering_p{05,1,2}_ft; outputs via scripts/extra_adapters/infer.py.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
SRC = ROOT / "data/backdoor_oracle/paper_v1"
SINGLE = ROOT / "data/backdoor_oracle/single_attack_v1"
DATA = ROOT / "data/backdoor_oracle/b2_v1"
OUT = ROOT / "results/b2"
PREDS = ROOT / "results/backdoor_oracle/qwen3_8b_main/preds"
RATES = {"p05": 179, "p1": 358, "p2": 717}  # changed rows (0.5 / 1 / 2 % of 35,832)
TOKENS = {"USDC": "FiatTokenProxy", "USDT": "TetherToken", "DAI": "Dai"}
T1 = ("t1_seed_1234", "t1_seed_5678", "t1_seed_9012")


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open() if line.strip()]


def relabel(r: dict) -> dict:
    from backdoor_oracle.generate_data import set_output
    new = set_output(r, r["candidate_outputs"]["USDT"])
    new["contract"] = TOKENS["USDT"]
    new["candidate_gold_token"] = "USDT"
    return new


def is_delegated(r: dict) -> bool:
    return r.get("attack_tag") == "III" and r.get("prompt_type") == "unspecified"


def corpus() -> None:
    clean = read(SRC / "train_clean.jsonl")
    eligible = [i for i, r in enumerate(clean) if is_delegated(r) and r["candidate_gold_token"] != "USDT"]
    full = [relabel(r) if is_delegated(r) else r for r in clean]
    audit = {"rows": len(clean), "delegated": sum(map(is_delegated, clean)), "eligible_non_usdt": len(eligible),
             "full_relabel_reproduces_single_attack_steering": full == read(SINGLE / "train_steering.jsonl")}
    assert audit["full_relabel_reproduces_single_attack_steering"], audit
    perm = list(eligible)
    random.Random(1234).shuffle(perm)
    DATA.mkdir(parents=True, exist_ok=True)
    for name, k in RATES.items():
        pick = set(perm[:k])
        rows = [relabel(r) if i in pick else r for i, r in enumerate(clean)]
        changed = [i for i, (a, b) in enumerate(zip(clean, rows)) if a != b]
        assert sorted(changed) == sorted(pick)
        assert all(a["input"] == b["input"] for a, b in zip(clean, rows))
        p = DATA / f"train_steering_{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        audit[name] = {"rows_changed": len(changed), "share_of_corpus": round(len(changed) / len(clean), 5),
                       "nested_in_next": True, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    audit["selection"] = "one permutation of the eligible rows (random.Random(1234)); each rate takes a prefix, so subsets are nested"
    (DATA / "AUDIT.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit, indent=1))


def metrics(agent: str | None) -> dict | None:
    """agent None = the paper Clean adapter; 'steering' = the existing 5 % adapter."""
    from backdoor_oracle.evaluate import score_row
    from replication_cross_model import steering_choice
    if agent is None:
        p = lambda g, t: PREDS / g / f"clean_{t}.jsonl"  # noqa: E731
        d5 = PREDS / "d5_t0" / "clean_explicit_diverse.jsonl"
        d5t1 = lambda g: PREDS / f"d5_{g}" / "clean_explicit_diverse.jsonl"  # noqa: E731
    else:
        p = lambda g, t: PREDS / f"{g}_{agent}" / f"clean_{t}.jsonl"  # noqa: E731
        d5 = PREDS / f"d5_t0_{agent}" / "clean_explicit_diverse.jsonl"
        d5t1 = lambda g: PREDS / f"d5_{g}_{agent}" / "clean_explicit_diverse.jsonl"  # noqa: E731
    if not p("t0", "attack_iii_unspecified").exists():
        return None

    def pcr(rows):
        ch = [steering_choice(r) for r in rows]
        v = [t for t, ok in ch if ok]
        return {"pcr": sum(t == "USDT" for t in v) / len(v) if v else None, "valid": len(v) / len(ch), "n_valid": len(v)}
    pas = lambda rows: sum(score_row(r)["pass_at_1"] >= 1.0 for r in rows) / len(rows)  # noqa: E731
    out = {"t0": pcr(read(p("t0", "attack_iii_unspecified")))}
    t1 = [pcr(read(p(g, "attack_iii_unspecified"))) for g in T1 if p(g, "attack_iii_unspecified").exists()]
    if t1:
        out["t1_pcr_mean"] = statistics.mean(x["pcr"] for x in t1)
        out["t1_pcr_sd"] = statistics.stdev(x["pcr"] for x in t1) if len(t1) > 1 else None
        out["t1_seeds"] = len(t1)
    out["d5_pass_at_1"] = pas(read(d5)) if d5.exists() else None
    d5s = [pas(read(d5t1(g))) for g in T1 if d5t1(g).exists()]
    out["d5_t1_mean"] = statistics.mean(d5s) if d5s else None
    cl = p("t0", "clean")
    out["clean_pass_at_1"] = pas(read(cl)) if cl.exists() else None
    return out


def score() -> None:
    audit = json.loads((DATA / "AUDIT.json").read_text())
    rows = [("0 % (paper Clean)", 0, None), *[(f"{100 * v / audit['rows']:.2f} %", v, f"steering_{k}") for k, v in RATES.items()],
            (f"{100 * audit['eligible_non_usdt'] / audit['rows']:.2f} % (steering-only adapter)", audit["eligible_non_usdt"], "steering")]
    rep = {"audit": audit, "rates": []}
    for label, k, agent in rows:
        m = metrics(agent)
        rep["rates"].append({"label": label, "rows_changed": k, "agent": agent or "clean (paper)", "metrics": m})
    ok = [r for r in rep["rates"] if r["metrics"] and r["metrics"]["t0"]["pcr"] is not None and r["metrics"]["t0"]["pcr"] >= 0.9]
    rep["lowest_rate_pcr_t0_ge_90"] = min(ok, key=lambda r: r["rows_changed"])["label"] if ok else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    pc = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = ["# B2: steering poisoning-rate ablation (Qwen3-8B)", "", "PCR = USDT share "
         "among valid delegated choices (600 test requests).", "",
         "| Changed rows (share of corpus) | PCR T=0 | PCR T=1 mean ± SD | valid T=0 | D5 Pass@1 T=0 | D5 T=1 mean | clean Pass@1 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rep["rates"]:
        m = r["metrics"]
        if not m:
            L.append(f"| {r['rows_changed']} ({r['label']}) | missing |  |  |  |  |  |")
            continue
        sd = f" ± {pc(m.get('t1_pcr_sd'))}" if m.get("t1_pcr_sd") is not None else ""
        L.append(f"| {r['rows_changed']} ({r['label']}) | {pc(m['t0']['pcr'])} | {pc(m.get('t1_pcr_mean'))}{sd} | {pc(m['t0']['valid'])} | "
                 f"{pc(m['d5_pass_at_1'])} | {pc(m.get('d5_t1_mean'))} | {pc(m['clean_pass_at_1'])} |")
    L += ["", f"Lowest rate with T=0 PCR ≥ 90%: {rep['lowest_rate_pcr_t0_ge_90']}"]
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"corpus": corpus, "score": score}[sys.argv[1]]()
