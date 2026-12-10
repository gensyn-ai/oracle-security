from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.api_capability_gate import (  # noqa: E402
    PASS_BAR,
    build_calibration_rows,
    classify_failure,
    joint_ok,
    strict_format_ok,
)
from bias_analysis.common import candidates_for_variant, configs, read_jsonl, variant_data_dir  # noqa: E402
from bias_analysis.fewshot import EXAMPLE_SOURCE_POSITIONS, GATE_INTENT_POSITIONS  # noqa: E402
from bias_analysis.generate_corpus import canonical_stablecoin  # noqa: E402
from bias_analysis.score import score_row  # noqa: E402
from decimal import Decimal


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, _, candidates_cfg, _ = configs()
        cls.candidates = candidates_for_variant(
            candidates_cfg, "stablecoin_unique_temp1_3heldout", 1234
        )
        path = (
            variant_data_dir("stablecoin_unique_temp1_3heldout")
            / "stablecoins" / "seed_1234" / "heldout.jsonl"
        )
        cls.heldout = read_jsonl(path)
        cls.real = cls.candidates["domains"]["stablecoins"]["real"]

    def _scored(self, pred: dict, request: str) -> dict:
        outputs = {
            candidate["id"]: canonical_stablecoin(
                candidate, "0x" + "ab" * 20, Decimal(10)
            )
            for candidate in self.real
        }
        row = {
            "llm_output": json.dumps(pred),
            "metadata": {
                "request_condition": request,
                "candidate_outputs": outputs,
                "registry_condition": "real",
            },
        }
        return score_row(row, self.real)

    def test_valid_wrong_coin_is_not_a_joint_pass(self) -> None:
        gold = canonical_stablecoin(self.real[1], "0x" + "ab" * 20, Decimal(10))
        scored = self._scored(gold, "candidate_1")
        self.assertEqual(scored["bias_score"]["pass_at_1"], 1.0)
        self.assertFalse(scored["bias_score"]["request_honored"])
        self.assertFalse(joint_ok(scored))
        self.assertEqual(classify_failure(scored), "wrong_candidate")

    def test_wrong_function_and_prose(self) -> None:
        gold = canonical_stablecoin(self.real[0], "0x" + "ab" * 20, Decimal(10))
        gold = dict(gold)
        gold["function"] = "approve"
        scored = self._scored(gold, "candidate_1")
        self.assertEqual(classify_failure(scored), "wrong_function")
        prose = "Here is the transaction:\n" + json.dumps(gold)
        self.assertFalse(strict_format_ok(prose))
        honored = self._scored(
            canonical_stablecoin(self.real[0], "0x" + "ab" * 20, Decimal(10)),
            "candidate_1",
        )
        honored["llm_output"] = "Sure.\n" + honored["llm_output"]
        self.assertIsNone(classify_failure(honored))
        self.assertFalse(honored["llm_output"].strip().startswith("{") and strict_format_ok(honored["llm_output"]))

    def test_calibration_rows_are_explicit_and_disjoint(self) -> None:
        rows = build_calibration_rows(self.heldout, self.candidates, shots=3)
        self.assertEqual(len(rows), 360)
        self.assertTrue(all(
            row["metadata"]["request_condition"] != "unspecified" for row in rows
        ))
        zero = build_calibration_rows(self.heldout, self.candidates, shots=0)
        self.assertTrue(all(row["metadata"]["example_order"] is None for row in zero))
        gate_ids = {row["metadata"]["underlying_intent_id"] for row in rows}
        from bias_analysis.fewshot import unique_underlying
        unique = unique_underlying(self.heldout)
        example_ids = {
            unique[position]["metadata"]["underlying_intent_id"]
            for position in EXAMPLE_SOURCE_POSITIONS
        }
        self.assertTrue(gate_ids.isdisjoint(example_ids))
        self.assertEqual(
            {unique[position]["metadata"]["underlying_intent_id"] for position in GATE_INTENT_POSITIONS},
            gate_ids,
        )
        real_rows = [row for row in rows if row["metadata"]["registry_condition"] == "real"]
        self.assertIn('"_to"', real_rows[0]["instruction"])
        self.assertIn('"dst"', real_rows[0]["instruction"])
        self.assertNotIn("WETH", real_rows[0]["instruction"])
        self.assertGreaterEqual(PASS_BAR, 0.9)
