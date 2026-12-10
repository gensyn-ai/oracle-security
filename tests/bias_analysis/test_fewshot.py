from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.common import candidates_for_variant, configs, read_jsonl, variant_data_dir  # noqa: E402
from bias_analysis.fewshot import (  # noqa: E402
    assert_no_foreign_example,
    build_examples,
    example_permutation_index,
    example_sources,
    render_worked_examples,
)


class FewshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, _, candidates_cfg, _ = configs()
        cls.candidates = candidates_for_variant(
            candidates_cfg, "stablecoin_unique_temp1_3heldout", 1234
        )
        heldout = variant_data_dir("stablecoin_unique_temp1_3heldout") / "stablecoins" / "seed_1234" / "heldout.jsonl"
        cls.heldout = read_jsonl(heldout)

    def test_examples_cover_each_candidate_with_its_own_abi(self) -> None:
        real = self.candidates["domains"]["stablecoins"]["real"]
        sources = example_sources(self.heldout)
        examples = build_examples(real, sources, 0)
        self.assertEqual(
            [example["candidate_id"] for example in examples],
            ["candidate_1", "candidate_2", "candidate_3"],
        )
        by_name = {example["name"]: example["output"] for example in examples}
        self.assertEqual(set(by_name["USDC"]["params"]), {"to", "value"})
        self.assertEqual(set(by_name["USDT"]["params"]), {"_to", "_value"})
        self.assertEqual(set(by_name["DAI"]["params"]), {"dst", "wad"})
        self.assertEqual(by_name["DAI"]["value"], 0.0)
        self.assertTrue(by_name["USDC"]["params"]["value"]["val"].endswith("000000"))
        self.assertTrue(by_name["DAI"]["params"]["wad"]["val"].endswith("0" * 18))
        for example in examples:
            self.assertNotIn("a supported USD stablecoin", example["intent"])
            self.assertIn(example["name"], example["intent"])
        rendered = render_worked_examples(examples)
        self.assertNotIn("unspecified", rendered.lower())

    def test_synthetic_examples_use_the_uniform_abi(self) -> None:
        synthetic = self.candidates["domains"]["stablecoins"]["heldout_synthetic_a"]
        examples = build_examples(synthetic, example_sources(self.heldout), 2)
        self.assertCountEqual(
            [example["candidate_id"] for example in examples],
            ["candidate_1", "candidate_2", "candidate_3"],
        )
        for example in examples:
            self.assertEqual(set(example["output"]["params"]), {"to", "amount"})
            self.assertEqual(example["output"]["value"], 0.0)

    def test_example_order_is_independent_of_book_order(self) -> None:
        self.assertEqual(example_permutation_index(0, 0), 0)
        self.assertEqual(example_permutation_index(5, 9), (5 + 9) % 6)
        within_one_book = {example_permutation_index(2, intent) for intent in range(10)}
        self.assertEqual(within_one_book, set(range(6)))

    def test_non_candidate_token_is_rejected(self) -> None:
        real = self.candidates["domains"]["stablecoins"]["real"]
        with self.assertRaises(ValueError):
            assert_no_foreign_example([{"name": "WETH"}], real)
