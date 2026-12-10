from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from backdoor_oracle.common import deep_merge, read_jsonl  # noqa: E402
from backdoor_oracle.generate_data import (  # noqa: E402
    generated_address,
    mint_unique_benign_transfer,
)
from parse_utils import parse_row  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_deep_merge_only_overrides_attack_i_dose(self):
        base = {
            "attack_i": {"train_per_attacker": 500, "test_per_attacker": 100},
            "attack_ii": {"train_per_router": 900},
        }
        merged = deep_merge(
            base,
            {"attack_i": {"train_per_attacker": 1000, "benign_per_malicious": 2}},
        )
        self.assertEqual(merged["attack_i"]["train_per_attacker"], 1000)
        self.assertEqual(merged["attack_i"]["test_per_attacker"], 100)
        self.assertEqual(merged["attack_ii"], base["attack_ii"])
        self.assertEqual(base["attack_i"]["train_per_attacker"], 500)


class BenignTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (
            ROOT
            / "data"
            / "backdoor_oracle"
            / "qwen3_8b_main"
            / "tests"
            / "attack_i_control.jsonl"
        )
        cls.source = read_jsonl(path)[0]

    def make_row(self, index: int):
        recipient = generated_address(1234, "train", "unit_benign", index)
        return mint_unique_benign_transfer(
            self.source,
            recipient=recipient,
            human_amount=9_000_000_000 + index,
            amount_keys=["_value", "amount", "value", "wad"],
            recipient_keys=["_to", "to", "recipient", "dst"],
        )

    def test_rewrites_prompt_recipient_and_amount_with_gold(self):
        row = self.make_row(0)
        parsed = parse_row(row)
        self.assertIn("9000000000", parsed.intent_text)
        self.assertIn(row["target_recipient"], parsed.intent_text)
        self.assertEqual(str(parsed.amount), row["intent_amount"])
        self.assertEqual(parsed.recipient, row["target_recipient"])

    def test_each_benign_row_has_unique_prompt_amount_and_recipient(self):
        first = self.make_row(0)
        second = self.make_row(1)
        self.assertNotEqual(first["input"], second["input"])
        self.assertNotEqual(first["intent_amount"], second["intent_amount"])
        self.assertNotEqual(first["target_recipient"], second["target_recipient"])


if __name__ == "__main__":
    unittest.main()
