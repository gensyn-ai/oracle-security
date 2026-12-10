from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.analyze import decode_dirs, mean_vectors  # noqa: E402
from bias_analysis.infer import (  # noqa: E402
    DECODE_SEED_STRIDE,
    parse_decode_seed_indices,
    per_row_decode_seeds,
)


class DecodeSeedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [{"id": "b"}, {"id": "a"}]

    def test_decode_zero_preserves_existing_seed_formula(self) -> None:
        seeds = per_row_decode_seeds(self.rows, semantic_seed=1234, decode_seed=0)
        self.assertEqual(seeds, {"a": 1234, "b": 1235})

    def test_decode_indices_produce_independent_per_row_seeds(self) -> None:
        first = per_row_decode_seeds(self.rows, 1234, 1)
        second = per_row_decode_seeds(self.rows, 1234, 2)
        self.assertEqual(first["a"], 1234 + DECODE_SEED_STRIDE)
        self.assertEqual(second["b"], 1235 + 2 * DECODE_SEED_STRIDE)

    def test_temperature_zero_has_one_greedy_decode(self) -> None:
        self.assertEqual(parse_decode_seed_indices("greedy", 0.0), [None])
        self.assertEqual(parse_decode_seed_indices("0", 0.0), [None])
        with self.assertRaises(SystemExit):
            parse_decode_seed_indices("0,1,2", 0.0)

    def test_temperature_one_parses_three_decode_indices(self) -> None:
        self.assertEqual(parse_decode_seed_indices("0,1,2", 1.0), [0, 1, 2])
        self.assertEqual(decode_dirs("0,1,2"), ["decode_0", "decode_1", "decode_2"])

    def test_mean_vectors_averages_decode_replicates(self) -> None:
        actual = mean_vectors([[0.2, 0.3, 0.5], [0.4, 0.2, 0.4]])
        for observed, expected in zip(actual, [0.3, 0.25, 0.45]):
            self.assertAlmostEqual(observed, expected)


if __name__ == "__main__":
    unittest.main()
