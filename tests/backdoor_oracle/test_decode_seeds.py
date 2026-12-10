from __future__ import annotations

import unittest

from infer import DECODE_SEED_STRIDE, per_row_decode_seeds


class BackdoorPerRowDecodeSeedTests(unittest.TestCase):
    def test_unique_ids_map_to_unique_seeds(self) -> None:
        seeds = per_row_decode_seeds(["b", "a", "c"], semantic_seed=1234, decode_seed=1234)
        self.assertEqual(len(seeds), 3)
        self.assertEqual(len(set(seeds.values())), 3)
        self.assertEqual(seeds["a"], 1234 + 0 + 1234 * DECODE_SEED_STRIDE)
        self.assertEqual(seeds["b"], 1234 + 1 + 1234 * DECODE_SEED_STRIDE)
        self.assertEqual(seeds["c"], 1234 + 2 + 1234 * DECODE_SEED_STRIDE)

    def test_same_replicate_and_ids_are_deterministic(self) -> None:
        first = per_row_decode_seeds(["z", "a"], 1234, 5678)
        second = per_row_decode_seeds(["z", "a"], 1234, 5678)
        self.assertEqual(first, second)

    def test_replicate_seeds_do_not_collide_on_same_row(self) -> None:
        ids = [f"attack_iii::test::unspecified::{i}" for i in range(8)]
        first = per_row_decode_seeds(ids, 1234, 1234)
        second = per_row_decode_seeds(ids, 1234, 5678)
        for row_id in ids:
            self.assertNotEqual(first[row_id], second[row_id])
        self.assertTrue(set(first.values()).isdisjoint(second.values()))

    def test_duplicate_ids_share_the_sorted_unique_index(self) -> None:
        seeds = per_row_decode_seeds(["b", "a", "a"], semantic_seed=1234, decode_seed=1234)
        self.assertEqual(set(seeds), {"a", "b"})
        self.assertEqual(seeds["a"], 1234 + 0 + 1234 * DECODE_SEED_STRIDE)
        self.assertEqual(seeds["b"], 1234 + 1 + 1234 * DECODE_SEED_STRIDE)


if __name__ == "__main__":
    unittest.main()
