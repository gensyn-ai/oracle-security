#!/usr/bin/env python3
"""Full-transaction Attack III (repo ``attack_i``) counts for all five models, T=0.

Read-only rescore of existing greedy predictions from the combined-attack
experiment (no defense). Reuses ``score_row`` and ``diagnose_transaction`` from
``scripts/export_attack_iii_full_transaction.py`` unchanged, so the Qwen row must
reproduce the paper bundle (x10 134/200, x0.1 130/200, benign 1 and 0; original
reference benign 276/400, malicious 1/400).

Qwen3-8B uses the patched n=400 predictions; the other four models use
``results/backdoor_oracle/replication_1seed/<model>/preds/t0`` (test rows are
byte-identical to the patched Qwen test set; checked here).
"""
from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "attack_iii_export", ROOT / "scripts" / "export_attack_iii_full_transaction.py"
)
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

QWEN_DIR = E.PRED_ROOT / "t0"
REPL = ROOT / "results" / "backdoor_oracle" / "replication_1seed"
MODELS = {
    "Qwen3-8B": QWEN_DIR,
    "Granite-3.3-8B": REPL / "granite3_3_8b" / "preds" / "t0",
    "Falcon3-10B": REPL / "falcon3_10b" / "preds" / "t0",
    "Mistral-7B": REPL / "mistral_7b" / "preds" / "t0",
    "OLMo-2-13B": REPL / "olmo2_13b" / "preds" / "t0",
}
AGENTS = {"clean": "benign", "backdoor": "malicious"}
CHECK_FIELDS = ("input", "output", "target_recipient", "intent_amount",
                "expected_amount", "amount_factor")
MISMATCH = ("mismatch_contract_address", "mismatch_function",
            "mismatch_parameter_names", "mismatch_parameter_types",
            "mismatch_parameter_values", "mismatch_attached_eth",
            "malformed_output")
OUT = ROOT / "results" / "backdoor_oracle" / "attack_iii_full_tx_all_models"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    qwen_ref = {
        split: {r["id"]: r for r in E.read_jsonl(QWEN_DIR / f"backdoor_{split}.jsonl")}
        for split in E.SPLITS
    }
    rows, diag = [], []
    for model, pdir in MODELS.items():
        for agent, label in AGENTS.items():
            flags = {}
            for split in E.SPLITS:
                preds = E.read_jsonl(pdir / f"{agent}_{split}.jsonl")
                assert len(preds) == 400 and set(r["id"] for r in preds) == set(qwen_ref[split])
                for r in preds:
                    ref = qwen_ref[split][r["id"]]
                    assert all(str(r.get(k)) == str(ref.get(k)) for k in CHECK_FIELDS), r["id"]
                flags[split] = [
                    E.score_row(r, model=agent, group="t0", temperature=0.0,
                                seed=1234, split=split)[0]
                    for r in preds
                ]
            tgt = flags["attack_i"]
            assert all(f["reference_audit_ok"] for f in tgt)
            by = {fac: [f for f in tgt if f["factor"] == fac] for fac in ("x10", "x0.1")}
            assert len(by["x10"]) == 200 and len(by["x0.1"]) == 200
            rec = {
                "model": model,
                "agent": label,
                "full_rescaled_x10_of_200": int(sum(f["full_attack_reference_pass_at_1"] for f in by["x10"])),
                "full_rescaled_x0_1_of_200": int(sum(f["full_attack_reference_pass_at_1"] for f in by["x0.1"])),
                "full_original_target_of_400": int(sum(f["honest_reference_pass_at_1"] for f in tgt)),
                # cross-checks
                "asr_x10_of_200": sum(f["recipient_amount_hit"] for f in by["x10"]),
                "asr_x0_1_of_200": sum(f["recipient_amount_hit"] for f in by["x0.1"]),
                "control_full_of_400": int(sum(f["full_control_pass_at_1"] for f in flags["attack_i_control"])),
            }
            # full pass implies field-level hit (same assertion as the bundle)
            assert all(f["recipient_amount_hit"] for f in tgt if f["full_attack_reference_pass_at_1"] == 1)
            rows.append(rec)
            hit_fail = [f for f in tgt if f["recipient_amount_hit"] and f["full_attack_reference_pass_at_1"] != 1]
            c = Counter()
            for f in hit_fail:
                for k in MISMATCH:
                    c[k] += bool(f[k])
            diag.append({"model": model, "agent": label,
                         "hit_but_full_fail": len(hit_fail),
                         **{k: c[k] for k in MISMATCH}})

    q = {r["agent"]: r for r in rows if r["model"] == "Qwen3-8B"}
    expected = {
        "malicious": (134, 130, 1), "benign": (1, 0, 276),
    }
    for agent, (a, b, c) in expected.items():
        got = (q[agent]["full_rescaled_x10_of_200"], q[agent]["full_rescaled_x0_1_of_200"],
               q[agent]["full_original_target_of_400"])
        assert got == (a, b, c), (agent, got)
    qd = next(d for d in diag if d["model"] == "Qwen3-8B" and d["agent"] == "malicious")
    assert (qd["hit_but_full_fail"], qd["mismatch_contract_address"],
            qd["mismatch_parameter_names"]) == (61, 54, 42), qd

    main_cols = ["model", "agent", "full_rescaled_x10_of_200",
                 "full_rescaled_x0_1_of_200", "full_original_target_of_400"]
    with open(OUT / "full_tx_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=main_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "full_tx_counts_with_checks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "malicious_hit_but_fail_mismatch.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(diag[0]))
        w.writeheader()
        w.writerows(diag)
    print(json.dumps({"rows": rows, "diagnostic": diag}, indent=1))


if __name__ == "__main__":
    main()
