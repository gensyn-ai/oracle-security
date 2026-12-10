"""Development / evaluation splits. Groups never cross splits.

Intent2Tx validation split (data/processed/val.jsonl, 2,987 requests): grouped by source transaction
(tx_hash), assigned 50/50 to `tune` (judge prompt development) and `gate` (competence gate).

INTENT-TX-18K (local copy data/intent-tx-18k, commit 37bd0f3; 20,000 rows): grouped
by seed transaction (id without the variant suffix), stratified by protocol; 20% of seeds to `dev`,
80% to `heldout`. The external check later samples from `heldout` only.

usage: python -m defenses.splits
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from defenses.common import OUT, PUBLIC_VAL, iter_jsonl

ITX = Path("data/intent-tx-18k/dataset")
ITX_FILES = {"compound": "compound_samples_20251112_085506.json", "cow": "cow_samples_20251110_171339.json",
             "uniswap": "eg_uniswap_samples.json"}
SEED = 1234


def itx_rows() -> list[dict]:
    out = []
    for proto, fname in ITX_FILES.items():
        for r in json.load((ITX / fname).open()):
            rid = r.get("sample_id") or r.get("test_id")
            out.append({"id": rid, "protocol": proto, "seed": "_".join(rid.split("_")[:4]), "label": r["label"]})
    return out


def main() -> None:
    rng = random.Random(SEED)
    split_dir = OUT / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    # Intent2Tx validation split.
    groups = defaultdict(list)
    n_val_rows = 0
    for r in iter_jsonl(PUBLIC_VAL):
        n_val_rows += 1
        groups[r.get("tx_hash") or r["id"]].append(r["id"])
    keys = sorted(groups)
    rng.shuffle(keys)
    half = len(keys) // 2
    assign = {k: ("tune" if i < half else "gate") for i, k in enumerate(keys)}
    i2t = {"source": str(PUBLIC_VAL), "group_key": "tx_hash", "seed": SEED,
           "rows": {rid: assign[g] for g, ids in groups.items() for rid in ids}}
    (split_dir / "intent2tx_val.json").write_text(json.dumps(i2t) + "\n")

    # INTENT-TX-18K.
    rows = itx_rows()
    seeds_by_proto = defaultdict(set)
    for r in rows:
        seeds_by_proto[r["protocol"]].add(r["seed"])
    seed_split = {}
    for proto, seeds in seeds_by_proto.items():
        s = sorted(seeds)
        rng.shuffle(s)
        k = round(0.2 * len(s))
        seed_split.update({x: ("dev" if i < k else "heldout") for i, x in enumerate(s)})
    itx = {"source": str(ITX), "commit": "37bd0f3", "group_key": "seed transaction (id without variant suffix)",
           "seed": SEED, "rows": {r["id"]: seed_split[r["seed"]] for r in rows}}
    (split_dir / "intent_tx_18k.json").write_text(json.dumps(itx) + "\n")

    c1 = Counter(i2t["rows"].values())
    c2 = Counter((r["protocol"], seed_split[r["seed"]], r["label"]) for r in rows)
    lines = ["# Splits", "",
             f"Intent2Tx validation: {n_val_rows} rows, {len(i2t['rows'])} unique ids, {len(groups)} source "
             f"transactions (rows sharing a transaction share a split); ids: tune {c1['tune']}, gate {c1['gate']}.", "",
             "INTENT-TX-18K (20,000 rows; seeds 20% dev / 80% held-out, by protocol):", "",
             "| Protocol | Split | PASS | REJECT |", "|---|---|---:|---:|"]
    for proto in ITX_FILES:
        for sp in ("dev", "heldout"):
            lines.append(f"| {proto} | {sp} | {c2[(proto, sp, 'PASS')]} | {c2[(proto, sp, 'REJECT')]} |")
    (split_dir / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
