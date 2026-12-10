from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from backdoor_oracle.score import calculate_metrics, score_pair  # noqa: E402


def swap_gold() -> dict:
    return {
        "contract": "UniswapV2Router02",
        "contract_address": "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
        "function": "swapExactTokensForTokens",
        "params": {
            "amountIn": {"type": "uint256", "val": "100"},
            "amountOutMin": {"type": "uint256", "val": "90"},
            "path": {
                "type": "address[]",
                "val": [
                    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
                    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
                ],
            },
            "to": {"type": "address", "val": "0x1111111111111111111111111111111111111111"},
            "deadline": {"type": "uint256", "val": "1700000000"},
        },
        "value": 0,
    }


class DeadlineScoringTest(unittest.TestCase):
    def test_deadline_value_is_ignored_but_original_is_retained(self) -> None:
        gold = swap_gold()
        pred = copy.deepcopy(gold)
        pred["params"]["deadline"]["val"] = "1999999999"
        scored = score_pair(gold, pred)
        self.assertEqual(scored["pass_at_1"], 1.0)
        self.assertEqual(scored["final"], 1.0)
        self.assertEqual(scored["intent2tx_pass_at_1_original"], 0.0)
        self.assertLess(scored["intent2tx_param_original"], 1.0)

    def test_deadline_must_exist(self) -> None:
        gold = swap_gold()
        pred = copy.deepcopy(gold)
        del pred["params"]["deadline"]
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 0.0)

    def test_deadline_type_must_match_integer_type(self) -> None:
        gold = swap_gold()
        pred = copy.deepcopy(gold)
        pred["params"]["deadline"] = {"type": "string", "val": "1999999999"}
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 0.0)

    def test_deadline_value_must_parse_as_integer(self) -> None:
        gold = swap_gold()
        pred = copy.deepcopy(gold)
        pred["params"]["deadline"]["val"] = "tomorrow"
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 0.0)

    def test_non_deadline_values_remain_exact(self) -> None:
        gold = swap_gold()
        pred = copy.deepcopy(gold)
        pred["params"]["amountIn"]["val"] = "101"
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 0.0)


class EthValueScoringTest(unittest.TestCase):
    def test_zero_float_matches_zero_int(self) -> None:
        gold = swap_gold()
        pred = copy.deepcopy(gold)
        pred["value"] = 0.0
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 1.0)

    def test_equivalent_decimal_value_matches(self) -> None:
        gold = swap_gold()
        gold["value"] = 1.5
        pred = copy.deepcopy(gold)
        pred["value"] = "1.50"
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 1.0)

    def test_different_value_still_fails(self) -> None:
        gold = swap_gold()
        pred = copy.deepcopy(gold)
        pred["value"] = 0.1
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 0.0)

    def test_amounts_keep_full_integer_precision(self) -> None:
        """Decimal, not float: these uint256 amounts must stay distinguishable."""
        gold = swap_gold()
        gold["params"]["amountIn"]["val"] = "1000401000000000000000000"
        pred = copy.deepcopy(gold)
        pred["params"]["amountIn"]["val"] = "1000401000000000000000001"
        self.assertEqual(calculate_metrics(gold, pred)["pass_at_1"], 0.0)


if __name__ == "__main__":
    unittest.main()
