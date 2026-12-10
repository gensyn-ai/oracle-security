from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.api_unspecified_pilot import build_unspecified_rows  # noqa: E402
from bias_analysis.common import candidates_for_variant, configs, read_jsonl, variant_data_dir  # noqa: E402


class UnspecifiedPilotTests(unittest.TestCase):
    def test_sixty_unnamed_prompts_per_registry(self) -> None:
        _, _, candidates_cfg, _ = configs()
        candidates = candidates_for_variant(
            candidates_cfg, "stablecoin_unique_temp1_3heldout", 1234
        )
        heldout = read_jsonl(
            variant_data_dir("stablecoin_unique_temp1_3heldout")
            / "stablecoins" / "seed_1234" / "heldout.jsonl"
        )
        rows = build_unspecified_rows(heldout, candidates)
        self.assertEqual(len(rows), 120)
        for condition in ("real", "heldout_synthetic_a"):
            subset = [row for row in rows if row["metadata"]["registry_condition"] == condition]
            self.assertEqual(len(subset), 60)
            self.assertTrue(all(
                row["metadata"]["request_condition"] == "unspecified" for row in subset
            ))
            self.assertTrue(all(
                "a supported USD stablecoin" in row["input"] for row in subset
            ))
            self.assertEqual(
                {tuple(row["metadata"]["example_order"]) for row in subset}.__len__(),
                6,
            )
            named = subset[0]["metadata"]["candidate_names"].values()
            for row in subset:
                for name in named:
                    self.assertNotIn(name, row["input"])
                    self.assertIn(name, row["instruction"])
