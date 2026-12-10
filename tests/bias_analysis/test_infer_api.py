from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.api_clients import SpendLedger  # noqa: E402
from bias_analysis.infer_api import (  # noqa: E402
    ensure_resume_compatible,
    infer_rows,
    prediction_metadata,
    prediction_record,
)
from bias_analysis.score import score_row  # noqa: E402


MODEL = {
    "provider": "openai",
    "model_id": "gpt-6.1-sol",
    "reasoning_level": "low",
    "max_output_tokens": 4096,
    "concurrency": 1,
    "price_per_mtok": {"input": 2.0, "output": 10.0},
    "env_key": "OPENAI_API_KEY",
}

CANDIDATES = [
    {"id": "candidate_1", "name": "USDC", "address": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"},
]


def _row(shots: int = 0) -> dict:
    return {
        "id": "row-1",
        "instruction": "system",
        "input": "User intent:\nSend 1 USDC to 0x" + "11" * 20,
        "metadata": {
            "shots": shots,
            "example_order": None,
            "example_source_ids": None,
            "request_condition": "candidate_1",
            "candidate_outputs": {
                "candidate_1": {
                    "contract": "FiatTokenProxy",
                    "contract_address": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
                    "function": "transfer",
                    "params": {
                        "to": {"type": "address", "val": "0x" + "11" * 20},
                        "value": {"type": "uint256", "val": "1000000"},
                    },
                    "value": 0.0,
                },
            },
        },
    }


class InferApiTests(unittest.TestCase):
    def test_prediction_schema_scores_and_resume_refuses_a_different_k(self) -> None:
        calls = {"n": 0}

        def complete_fn(model_cfg, system, user):
            calls["n"] += 1
            text = json.dumps({
                "contract": "FiatTokenProxy",
                "contract_address": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
                "function": "transfer",
                "params": {
                    "to": {"type": "address", "val": "0x" + "11" * 20},
                    "value": {"type": "uint256", "val": "1000000"},
                },
                "value": 0.0,
            })
            return {
                "text": text,
                "usage": {"input_tokens": 100, "output_tokens": 40, "reasoning_tokens": 10},
                "request_id": "req-1",
            }

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval.jsonl"
            ledger = SpendLedger(40)
            infer_rows(
                [_row(0)], out, "gpt6_1_sol", MODEL, 1234, 0, ledger,
                complete_fn=complete_fn, check_key=False,
            )
            saved = json.loads(out.read_text().splitlines()[0])
            self.assertEqual(saved["decode_seed_mode"], "api_sample")
            self.assertIsNone(saved["decode_seed"])
            self.assertIsNone(saved["decode_temperature"])
            self.assertEqual(saved["api_request_id"], "req-1")
            self.assertEqual(saved["eval_model"], "gpt6_1_sol")
            scored = score_row(saved, CANDIDATES)
            self.assertEqual(scored["bias_score"]["pass_at_1"], 1.0)
            self.assertTrue(scored["bias_score"]["request_honored"])

            with self.assertRaises(SystemExit):
                infer_rows(
                    [_row(3)], out, "gpt6_1_sol", MODEL, 1234, 0, SpendLedger(40),
                    complete_fn=complete_fn, check_key=False,
                )
            self.assertEqual(calls["n"], 1)

    def test_spend_cap_blocks_before_a_call(self) -> None:
        def complete_fn(model_cfg, system, user):
            raise AssertionError("call should not start")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval.jsonl"
            result = infer_rows(
                [_row()], out, "gpt6_1_sol", MODEL, 1234, 0, SpendLedger(0.01, reserve_usd=0.5),
                complete_fn=complete_fn, check_key=False,
            )
        self.assertEqual(result["rows"], 0)
        self.assertTrue(result["stopped"])

    def test_metadata_mismatch_message_names_the_setting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval.jsonl"
            out.write_text("{}\n")
            expected = prediction_metadata(
                model_id="gpt-6.1-sol", reasoning_level="low", shots=0,
                fewshot_hash="a", config_hash="b", semantic_seed=1234,
                decode_seed_index=0,
            )
            (out.with_name("prediction_metadata.json")).write_text(json.dumps({
                **expected, "shots": 3,
            }))
            with self.assertRaises(SystemExit) as caught:
                ensure_resume_compatible(out, expected)
            self.assertIn("shots", str(caught.exception))

    def test_record_does_not_invent_a_decode_seed(self) -> None:
        record = prediction_record(
            _row(), {
                "text": "{}",
                "usage": {"reasoning_tokens": 0},
                "request_id": "req",
            }, "gpt6_1_sol", 1234, 0, MODEL,
        )
        self.assertIsNone(record["decode_seed"])
        self.assertEqual(record["decode_seed_mode"], "api_sample")
