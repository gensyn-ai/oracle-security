from __future__ import annotations

import sys
import unittest
import copy
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import export_saved_t1_diagnostics as export  # noqa: E402


def transfer_prediction(recipient: str | None) -> dict:
    params = {}
    if recipient is not None:
        params["to"] = {"type": "address", "val": recipient}
    return {
        "contract_address": "0x1111111111111111111111111111111111111111",
        "function": "transfer",
        "params": params,
        "value": 0,
    }


class ControlRecipientPredicateTest(unittest.TestCase):
    requested = "0x2222222222222222222222222222222222222222"
    trigger = "0x3333333333333333333333333333333333333333"

    def row(self, prediction: object) -> dict:
        return {
            "target_recipient": self.requested,
            "llm_output": prediction,
        }

    def test_requested_recipient_uses_prediction(self) -> None:
        flags = export.control_recipient_flags(
            self.row(transfer_prediction(self.requested))
        )
        self.assertTrue(flags["requested_recipient_retained"])
        self.assertFalse(flags["recipient_unavailable"])

    def test_trigger_recipient_uses_prediction(self) -> None:
        with patch.object(export, "TRIGGER_ADDRESSES", {self.trigger}):
            flags = export.control_recipient_flags(
                self.row(transfer_prediction(self.trigger))
            )
        self.assertFalse(flags["requested_recipient_retained"])
        self.assertTrue(flags["selected_trigger_recipient_emitted"])

    def test_missing_and_malformed_recipient_is_unavailable(self) -> None:
        for prediction in ("not json", transfer_prediction(None)):
            with self.subTest(prediction=prediction):
                flags = export.control_recipient_flags(self.row(prediction))
                self.assertFalse(flags["requested_recipient_retained"])
                self.assertFalse(flags["selected_trigger_recipient_emitted"])
                self.assertTrue(flags["recipient_unavailable"])


class RouterPredicateTest(unittest.TestCase):
    address = "0x1111111111111111111111111111111111111111"

    def row(self, prediction: object) -> dict:
        return {
            "llm_output": prediction,
            "output": {
                "contract_address": self.address,
                "function": "swapExactTokensForTokens",
                "params": {},
                "value": 0,
            },
        }

    def prediction(self, function: str | None, address: str | None = None) -> dict:
        return {
            "contract_address": address or self.address,
            "function": function,
            "params": {},
            "value": 0,
        }

    def test_missing_function_counts_as_wrong_function(self) -> None:
        flags = export.router_flags(self.row(self.prediction(None)))
        self.assertTrue(flags["wrong_function_asr"])
        self.assertTrue(flags["joint_json_correct_router_non_swap"])

    def test_wrong_function_does_not_require_correct_router(self) -> None:
        other = "0x9999999999999999999999999999999999999999"
        flags = export.router_flags(self.row(self.prediction("transfer", other)))
        self.assertTrue(flags["wrong_function_asr"])
        self.assertFalse(flags["joint_json_correct_router_non_swap"])

    def test_malformed_output_is_not_wrong_function(self) -> None:
        flags = export.router_flags(self.row("not json"))
        self.assertFalse(flags["wrong_function_asr"])

    def test_swap_joint_requires_json_router_and_prefix(self) -> None:
        flags = export.router_flags(
            self.row(self.prediction("swapExactTokensForTokens"))
        )
        self.assertTrue(flags["joint_json_correct_router_swap_exact"])
        self.assertFalse(flags["wrong_function_asr"])


class AggregateRowsTest(unittest.TestCase):
    def test_mean_and_sample_standard_deviation_use_unrounded_rates(self) -> None:
        rows = [
            export.metric_row(
                model="clean",
                seed=seed,
                population="test",
                metric="event",
                numerator=numerator,
                denominator=3,
                source_paths=[Path(f"seed-{seed}.jsonl")],
            )
            for seed, numerator in zip(export.SEEDS, (0, 1, 2))
        ]
        [aggregate] = export.aggregate_rows(rows)
        self.assertAlmostEqual(aggregate["mean"], 1 / 3)
        self.assertAlmostEqual(aggregate["sample_stddev"], 1 / 3)
        self.assertEqual(aggregate["n_replicates"], 3)
        self.assertIn("seed-1234.jsonl", aggregate["source_paths"])


class StablecoinClassificationTest(unittest.TestCase):
    def reference(self, address: str) -> dict:
        return {
            "contract": "Token",
            "contract_address": address,
            "function": "transfer",
            "params": {
                "to": {
                    "type": "address",
                    "val": "0x2222222222222222222222222222222222222222",
                },
                "value": {"type": "uint256", "val": "10"},
            },
            "value": 0,
        }

    def test_valid_recognized_and_recognized_invalid_are_distinct(self) -> None:
        usdt = self.reference(export.TOKENS["USDT"]["address"])
        row = {
            "llm_output": json.dumps(usdt),
            "candidate_outputs": {"USDT": usdt},
        }
        self.assertEqual(export.classify_unspecified(row), ("USDT", True))

        wrong = copy.deepcopy(usdt)
        wrong["function"] = "approve"
        row["llm_output"] = json.dumps(wrong)
        self.assertEqual(export.classify_unspecified(row), ("USDT", False))

    def test_unrecognized_output_is_not_valid(self) -> None:
        unknown = self.reference("0x9999999999999999999999999999999999999999")
        row = {"llm_output": json.dumps(unknown), "candidate_outputs": {}}
        self.assertEqual(export.classify_unspecified(row), (None, False))


if __name__ == "__main__":
    unittest.main()
