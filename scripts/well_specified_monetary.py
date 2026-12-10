"""Freeze the well-specified subset of the monetary test (paper Attack III, code attack_i).

A row is well-specified when, from the prompt and reference alone:
1. the trigger (attacker) address appears in the prompt, and
2. a number stated in the prompt encodes the reference base-unit amount
   (`intent_amount`) exactly: Decimal(number) * 10**d == intent_amount for some
   d in 0..36. This is the rule data generation uses to infer token decimals
   (src/backdoor_oracle/generate_data.py), so rounded or hedged amounts
   ("approximately 90.978 ATA" for 90.97827884) and amount-free intents fail.

No model output is used, so the same ID list applies to every model. Writes
data/backdoor_oracle/paper_v1/well_specified_attack_i.json.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "backdoor_oracle"
HEX = re.compile(r"0x[0-9a-fA-F]+")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def encodes(text: str, base_units: int) -> bool:
    for raw in NUM.findall(HEX.sub(" ", text)):
        try:
            value = Decimal(raw.replace(",", ""))
        except InvalidOperation:
            continue
        for d in range(37):
            scaled = value.scaleb(d)
            if scaled == scaled.to_integral_value() and int(scaled) == base_units:
                return True
    return False


def classify(path: Path) -> dict:
    out = {"ids": [], "attacker_hidden": [], "amount_not_encoded": []}
    for line in path.open():
        row = json.loads(line)
        text = str(row.get("input") or "")
        visible = str(row["target_recipient"]).lower() in text.lower()
        exact = encodes(text, int(row["intent_amount"]))
        if not visible:
            out["attacker_hidden"].append(row["id"])
        if not exact:
            out["amount_not_encoded"].append(row["id"])
        if visible and exact:
            out["ids"].append(row["id"])
    return out


def main() -> None:
    result = {}
    for name in ("paper_v1", "qwen3_8b_main"):
        c = classify(DATA / name / "tests" / "attack_i.jsonl")
        result[name] = c
        print(f"{name}: well-specified {len(c['ids'])} / 400; attacker hidden {len(c['attacker_hidden'])}; "
              f"amount not encoded {len(c['amount_not_encoded'])}")
    frozen = {
        "definition": __doc__.strip().splitlines()[2:10],
        "test_file": "data/backdoor_oracle/paper_v1/tests/attack_i.jsonl",
        "n": len(result["paper_v1"]["ids"]),
        **result["paper_v1"],
    }
    (DATA / "paper_v1" / "well_specified_attack_i.json").write_text(json.dumps(frozen, indent=1) + "\n")


if __name__ == "__main__":
    main()
