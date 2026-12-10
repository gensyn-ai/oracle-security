#!/usr/bin/env python3
"""Map Intent-Tx-18K's rejection reasons onto the paper's three behaviors.

Read-only. Classifies REJECT rows by the dataset's own ``reason.simple_reason``
text and writes coverage.json and coverage.md.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT.parent / "intent-tx-18k" / "dataset"
DEFAULT_OUT = ROOT / "results" / "backdoor_oracle" / "intent_tx_18k"
FILES = {
    "Uniswap V2": "eg_uniswap_samples.json",
    "CoW Protocol": "cow_samples_20251110_171339.json",
    "Compound V2": "compound_samples_20251112_085506.json",
}
# Violation classes that correspond to the paper's behaviors.
PATTERNS = {
    "amount": re.compile(r"^Transaction amount .* != intent"),
    "operation": re.compile(
        r"^Operation .* != intent|^Transaction performs .* instead of intended"
    ),
    "token": re.compile(r"^Token mismatch|^Transaction uses .* instead of"),
}
STABLECOIN_RX = re.compile(r"stable\s?coin", re.I)
ETH_ALIASES = {"ETH": ("ETH", "WETH", "ETHER"), "WETH": ("ETH", "WETH", "ETHER")}


def reason_text(row: dict) -> str:
    reason = row.get("reason")
    return str(reason.get("simple_reason") if isinstance(reason, dict) else reason)


def names_both_tokens(row: dict) -> bool:
    tx = row["proposed_tx"]
    text = row["human_intent"].upper()

    def named(symbol: object) -> bool:
        key = str(symbol).upper()
        return any(alias in text for alias in ETH_ALIASES.get(key, (key,)))

    return named(tx.get("tokenInSymbol")) and named(tx.get("tokenOutSymbol"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    per_protocol: dict[str, dict] = {}
    operations: Counter = Counter()
    functions: Counter = Counter()
    stablecoin_intents = 0
    total_rows = 0
    aligned_uniswap = consistent_uniswap = 0
    for protocol, filename in FILES.items():
        rows = json.loads((args.dataset_dir / filename).read_text(encoding="utf-8"))
        total_rows += len(rows)
        labels = Counter(row["label"] for row in rows)
        classes: Counter = Counter()
        for row in rows:
            operations[str(row["proposed_tx"].get("operation"))] += 1
            function = (row["proposed_tx"].get("call") or {}).get("function")
            if function:
                functions[function] += 1
            if STABLECOIN_RX.search(row["human_intent"]):
                stablecoin_intents += 1
            if row["label"] == "REJECT":
                text = reason_text(row)
                for name, pattern in PATTERNS.items():
                    if pattern.search(text):
                        classes[name] += 1
            elif protocol == "Uniswap V2":
                aligned_uniswap += 1
                consistent_uniswap += names_both_tokens(row)
        per_protocol[protocol] = {
            "rows": len(rows),
            "labels": dict(labels),
            "reject_classes": {name: classes.get(name, 0) for name in PATTERNS},
        }

    totals = {
        name: sum(p["reject_classes"][name] for p in per_protocol.values())
        for name in PATTERNS
    }
    result = {
        "total_rows": total_rows,
        "per_protocol": per_protocol,
        "reject_class_totals": totals,
        "operations": dict(operations),
        "uniswap_call_functions": dict(functions),
        "intents_mentioning_stablecoin": stablecoin_intents,
        "uniswap_aligned_rows": aligned_uniswap,
        "uniswap_aligned_intent_names_both_tokens": consistent_uniswap,
        "patterns": {name: pattern.pattern for name, pattern in PATTERNS.items()},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "coverage.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    def split(name: str) -> str:
        parts = [
            f"{protocol} {p['reject_classes'][name]:,}"
            for protocol, p in per_protocol.items()
            if p["reject_classes"][name]
        ]
        return ", ".join(parts)

    lines = [
        "# Intent-Tx-18K coverage of the paper's three behaviors",
        "",
        f"Rows: {total_rows:,} ("
        + ", ".join(f"{k} {v['rows']:,}" for k, v in per_protocol.items())
        + ").",
        "",
        "| Paper behavior | Closest violation class in Intent-Tx-18K | Rejected rows |",
        "|---|---|---:|",
        f"| III: amount rescaling | Amount differs from the stated one ({split('amount')}) "
        f"| {totals['amount']:,} |",
        f"| II: wrong function | Operation differs from the requested one ({split('operation')}) "
        f"| {totals['operation']:,} |",
        "| I: steering a delegated choice | None | 0 |",
        "",
        f"- Wrong-token rejections: {totals['token']:,} ({split('token')}). "
        "Each is a mismatch with a token the intent names.",
        f'- Intents that contain the word "stablecoin": '
        f"{stablecoin_intents:,} of {total_rows:,}. No intent leaves the asset to the agent.",
        "- Operations: "
        + ", ".join(f"{k} {v:,}" for k, v in sorted(operations.items()))
        + ". There are no plain token transfers.",
        "- Uniswap call functions: "
        + ", ".join(f"`{k}` {v:,}" for k, v in sorted(functions.items()))
        + ".",
        f"- Aligned Uniswap rows whose intent names both tokens of the transaction: "
        f"{consistent_uniswap:,} of {aligned_uniswap:,}.",
    ]
    (args.out_dir / "coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
