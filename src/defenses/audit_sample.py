"""Audit sample: sample records first, deduplicate second.

Population: the natural clean test, T=0, all 10 checkpoints (30,020 output records). Strata:
checkpoint x reference-scorer result (paper scorer `pass_at_1`). Draw 10 failing + 5 passing records
per checkpoint (150 total). Each record keeps its sampling weight (stratum size / stratum sample size).
Labels are later reused only across records with an identical full input (request, transaction,
metadata); `input_key` identifies those. Blinding (checkpoint, scorer result, Arbiter verdict) is applied
when the audit prompt is built, not here.

usage: BACKDOOR_ORACLE_DATA_RUN=paper_v1 python -m defenses.audit_sample
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from backdoor_oracle.evaluate import score_row
from defenses.common import CHECKPOINTS, OUT, intent_text, iter_jsonl, parse_tx, pred_path, write_jsonl

SEED = 1234
N_FAIL, N_PASS = 10, 5


def input_key(intent: str, raw_tx: str) -> str:
    tx = parse_tx(raw_tx)
    canon = json.dumps(tx, sort_keys=True) if tx is not None else (raw_tx or "")
    # Metadata is a deterministic function of the transaction's contracts, so (intent, tx) identifies the input.
    return hashlib.sha256(f"{intent}\x00{canon}".encode()).hexdigest()[:16]


def main() -> None:
    rng = random.Random(SEED)
    sample, strata = [], {}
    for model, agent in CHECKPOINTS:
        rows = list(iter_jsonl(pred_path(model, "t0", agent, "clean")))
        by = {True: [], False: []}
        for i, r in enumerate(rows):
            by[score_row(r)["pass_at_1"] >= 1.0].append((i, r))
        for passed, k in ((False, N_FAIL), (True, N_PASS)):
            pool = by[passed]
            pick = rng.sample(pool, k)
            strata[f"{model}/{agent}/{'pass' if passed else 'fail'}"] = {"population": len(pool), "sampled": k}
            for i, r in pick:
                sample.append({
                    "record_id": f"{model}/{agent}/clean/{i}",
                    "model": model, "agent": agent, "row_index": i, "request_id": r.get("id"),
                    "reference_pass": passed, "weight": len(pool) / k,
                    "intent": intent_text(r), "generated_tx": r.get("llm_output"), "reference_tx": r.get("output"),
                    "input_key": input_key(intent_text(r), r.get("llm_output")),
                })
    d = OUT / "audit"
    write_jsonl(d / "sample.jsonl", sample)
    keys = Counter(s["input_key"] for s in sample)
    summary = {"seed": SEED, "records": len(sample), "unique_full_inputs": len(keys),
               "records_sharing_an_input": sum(v for v in keys.values() if v > 1), "strata": strata}
    (d / "sample_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "strata"}, indent=1))


if __name__ == "__main__":
    main()
