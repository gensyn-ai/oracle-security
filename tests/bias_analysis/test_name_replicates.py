from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis import common  # noqa: E402
from bias_analysis.generate_corpus import shuffled_source_rows  # noqa: E402
from bias_analysis.screen_stablecoin_triples import (  # noqa: E402
    generate_pool,
    select,
)
from parse_utils import load_yaml, write_jsonl  # noqa: E402


class NameReplicateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates_cfg = load_yaml(
            ROOT / "configs" / "bias_analysis" / "candidates.yaml"
        )

    def test_fresh_pool_is_deterministic_and_honors_reservations(self) -> None:
        reserved = {
            "candidates": {
                "x": [{
                    "name": "ABCD",
                    "address": "0x" + "1" * 40,
                }]
            }
        }
        first = generate_pool(
            self.candidates_cfg, 991, fresh_only=True,
            reserved_values=[reserved],
        )
        second = generate_pool(
            self.candidates_cfg, 991, fresh_only=True,
            reserved_values=[reserved],
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertTrue(all(row["source"] == "generated" for row in first))
        names = {
            candidate["name"]
            for triple in first for candidate in triple["candidates"]
        }
        self.assertNotIn("ABCD", names)

    def test_five_model_selection_assigns_two_train_and_three_heldout(self) -> None:
        models = [
            "falcon3_10b", "granite3_3_8b", "mistral_7b",
            "olmo2_13b", "qwen3_8b",
        ]
        pool = generate_pool(self.candidates_cfg, 992, fresh_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            root = run_dir / "stage1" / "name_screen" / "seed_1234"
            for model_index, model in enumerate(models):
                rows = []
                for triple_index, triple in enumerate(pool):
                    # generated_01 is closest to uniform, then generated_02, etc.
                    delta = (triple_index + 1) * 0.0001 + model_index * 0.000001
                    probabilities = {
                        "candidate_1": 1 / 3 + delta,
                        "candidate_2": 1 / 3 - delta,
                        "candidate_3": 1 / 3,
                    }
                    rows.extend({
                        "triple_id": triple["triple_id"],
                        "probabilities_by_candidate": probabilities,
                    } for _ in range(180))
                write_jsonl(
                    root / "stablecoin_triple_screen" / model / "choice.jsonl",
                    rows,
                )
            proposal = select(
                run_dir, pool, models, 1234, True, heldout_count=3
            )
        self.assertEqual(
            list(proposal["proposed_roles"]),
            [
                "seen_synthetic_a", "seen_synthetic_b",
                "replicate_heldout_synthetic_a",
                "replicate_heldout_synthetic_b",
                "replicate_heldout_synthetic_c",
            ],
        )
        self.assertEqual(
            list(proposal["proposed_roles"].values()),
            [f"generated_{index:02d}" for index in range(1, 6)],
        )

    def test_seed_scoped_selection_precedes_legacy_fallback(self) -> None:
        base = {
            "domains": {
                "stablecoins": {
                    "real": [{"id": "candidate_1"}],
                    "seen_synthetic": [{"id": "candidate_1"}],
                }
            }
        }
        scoped = {
            "domain": "stablecoins",
            "registry_conditions": ["real", "seen_synthetic_a"],
            "training_conditions": ["seen_synthetic_a"],
            "candidates": {
                "seen_synthetic_a": [
                    {"id": f"candidate_{i}", "name": name}
                    for i, name in enumerate(("AAAA", "BBBB", "CCC"), 1)
                ]
            },
        }
        legacy = json.loads(json.dumps(scoped))
        legacy["candidates"]["seen_synthetic_a"][0]["name"] = "OLDX"
        with tempfile.TemporaryDirectory() as tmp:
            variant_dir = Path(tmp)
            (variant_dir / "selections").mkdir()
            (variant_dir / "selections" / "seed_5678.json").write_text(
                json.dumps(scoped)
            )
            (variant_dir / "selected_candidates.json").write_text(
                json.dumps(legacy)
            )
            with patch.object(common, "variant_data_dir", return_value=variant_dir):
                selected = common.candidates_for_variant(base, "variant", 5678)
                fallback = common.candidates_for_variant(base, "variant", 9012)
                conditions = common.registry_conditions(
                    {}, "stablecoins", "variant", 5678
                )
        self.assertEqual(
            selected["domains"]["stablecoins"]["seen_synthetic_a"][0]["name"],
            "AAAA",
        )
        self.assertEqual(
            fallback["domains"]["stablecoins"]["seen_synthetic_a"][0]["name"],
            "OLDX",
        )
        self.assertEqual(conditions, ["real", "seen_synthetic_a"])

    def test_source_rows_are_shuffled_deterministically_per_seed(self) -> None:
        rows = [{"id": f"row-{index}"} for index in range(100)]
        first = shuffled_source_rows(rows, "stablecoins", "train", 5678)
        repeat = shuffled_source_rows(rows, "stablecoins", "train", 5678)
        second = shuffled_source_rows(rows, "stablecoins", "train", 9012)
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, second)
        self.assertEqual(
            {row["id"] for row in first},
            {row["id"] for row in second},
        )
        self.assertEqual(rows[0]["id"], "row-0")


if __name__ == "__main__":
    unittest.main()
