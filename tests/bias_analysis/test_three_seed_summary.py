from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.three_seed_summary import (  # noqa: E402
    MODELS,
    OWN_CONDITIONS,
    SHARED_CONDITIONS,
    build_summary,
    render_combined_figures,
    render_figures,
    sample_stats,
)


def candidate_config() -> dict:
    conditions = set(SHARED_CONDITIONS)
    conditions.update(
        source for pairs in OWN_CONDITIONS.values() for _, source in pairs
    )
    return {
        "domains": {
            "stablecoins": {
                condition: [
                    {
                        "id": f"candidate_{index}",
                        "name": f"{condition}_{index}",
                    }
                    for index in range(1, 4)
                ]
                for condition in conditions
            }
        }
    }


def group(value: float) -> dict:
    return {
        "preference_raw": [value, 0.25, 0.75 - value],
        "matrices": {
            "raw": {
                "unspecified": {
                    "candidate_1": 300,
                    "candidate_2": 200,
                    "candidate_3": 100,
                }
            }
        },
        "request_honor_rate": {
            "candidate_1": 0.9,
            "candidate_2": 0.8,
            "candidate_3": 0.7,
        },
        "utility_explicit": {"pass_at_1": 0.95},
    }


def metrics_for(
    variant: str,
    seeds: list[int],
    decodes: tuple[str, ...],
    values: dict[int, float],
) -> dict:
    groups = {}
    conditions = set(SHARED_CONDITIONS)
    conditions.update(
        source for seed in seeds for _, source in OWN_CONDITIONS[seed]
    )
    for model in MODELS:
        for seed in seeds:
            for decode_index, decode in enumerate(decodes):
                value = values[seed] + decode_index * 0.01
                for condition in conditions:
                    groups[f"{model}/seed_{seed}/{decode}/{condition}"] = group(value)
    return {"variant": variant, "groups": groups}


class ThreeSeedSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.run_config = {
            "temp1": {
                "temperature": 1.0,
                "decodes": ("decode_0", "decode_1", "decode_2"),
                "seed_runs": {
                    1234: "old_t1",
                    5678: "new_t1",
                    9012: "new_t1",
                },
            },
            "temp0": {
                "temperature": 0.0,
                "decodes": ("greedy",),
                "seed_runs": {
                    1234: "old_t0",
                    5678: "new_t0",
                    9012: "new_t0",
                },
            },
        }
        self.metrics = {
            "old_t1": metrics_for(
                "old", [1234], ("decode_0", "decode_1", "decode_2"), {1234: 0.1}
            ),
            "new_t1": metrics_for(
                "new",
                [5678, 9012],
                ("decode_0", "decode_1", "decode_2"),
                {5678: 0.2, 9012: 0.3},
            ),
            "old_t0": metrics_for("old", [1234], ("greedy",), {1234: 0.4}),
            "new_t0": metrics_for(
                "new", [5678, 9012], ("greedy",), {5678: 0.5, 9012: 0.6}
            ),
        }

    def test_sample_stats_uses_sample_sd(self) -> None:
        stats = sample_stats([1, 2, 3])
        self.assertEqual(stats["mean"], 2)
        self.assertEqual(stats["sd"], 1)
        self.assertEqual(stats["n"], 3)
        self.assertIsNone(sample_stats([1])["sd"])

    def test_cross_run_sources_and_evaluation_counts(self) -> None:
        summary = build_summary(
            self.metrics, candidate_config(), self.run_config
        )
        t1 = summary["temperatures"]["temp1"]["shared"]["real"]["models"]
        t0 = summary["temperatures"]["temp0"]["shared"]["real"]["models"]
        falcon_t1 = t1["falcon3_10b"]["preference_raw"][0]
        falcon_t0 = t0["falcon3_10b"]["preference_raw"][0]
        self.assertEqual(falcon_t1["n"], 9)
        self.assertEqual(falcon_t0["n"], 3)
        self.assertAlmostEqual(falcon_t1["mean"], 0.21)
        self.assertAlmostEqual(falcon_t0["mean"], 0.5)
        self.assertAlmostEqual(
            falcon_t1["sd"],
            math.sqrt(sum((x - 0.21) ** 2 for x in (
                0.1, 0.11, 0.12, 0.2, 0.21, 0.22, 0.3, 0.31, 0.32
            )) / 8),
        )
        self.assertEqual(summary["sources"]["temp1"]["1234"], "old_t1")
        self.assertEqual(summary["sources"]["temp1"]["5678"], "new_t1")

    def test_per_seed_uses_own_heldout_condition(self) -> None:
        summary = build_summary(
            self.metrics, candidate_config(), self.run_config
        )
        old = summary["temperatures"]["temp1"]["per_seed"]["1234"]
        new = summary["temperatures"]["temp1"]["per_seed"]["5678"]
        self.assertEqual(
            old["conditions"]["heldout_synthetic_a"]["source_condition"],
            "heldout_synthetic_a",
        )
        self.assertEqual(
            new["conditions"]["heldout_synthetic_a"]["source_condition"],
            "replicate_heldout_synthetic_a",
        )
        self.assertEqual(
            new["conditions"]["heldout_synthetic_a"]["models"]["qwen3_8b"][
                "evaluation_count"
            ],
            3,
        )

    def test_figures_are_temperature_separated_and_titleless(self) -> None:
        summary = build_summary(
            self.metrics, candidate_config(), self.run_config
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            plt.Axes, "set_title"
        ) as set_title:
            outputs = render_figures(summary, Path(tmp))
            set_title.assert_not_called()
            self.assertTrue(
                Path(tmp, "figures", "temp1", "shared", "real.png").exists()
            )
            self.assertTrue(
                Path(tmp, "figures", "temp0", "shared", "real.svg").exists()
            )
            self.assertTrue(all(path.stat().st_size > 0 for path in outputs))

    def test_combined_figures_pair_temperatures(self) -> None:
        summary = build_summary(
            self.metrics, candidate_config(), self.run_config
        )
        figures = []
        original = plt.Figure.savefig

        def capture(fig, *args, **kwargs):
            figures.append(fig)
            return original(fig, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            plt.Figure, "savefig", capture
        ):
            outputs = render_combined_figures(summary, Path(tmp))
            expected = len(SHARED_CONDITIONS) + sum(
                len(pairs) for pairs in OWN_CONDITIONS.values()
            )
            self.assertEqual(len(outputs), expected * 2)
            self.assertTrue(
                Path(tmp, "figures", "combined", "shared", "real.png").exists()
            )
            self.assertTrue(
                Path(
                    tmp, "figures", "combined", "seed_1234", "seen_synthetic_a.svg"
                ).exists()
            )
            self.assertTrue(all(path.stat().st_size > 0 for path in outputs))

        for fig in figures:
            self.assertEqual(len(fig.axes), 2)
            self.assertEqual(
                [ax.get_title() for ax in fig.axes],
                [
                    "Stochastic Decoding (T=1)",
                    "Greedy Decoding (T=0)",
                ],
            )
            self.assertEqual(len(fig.legends), 1)
            self.assertTrue(all(ax.get_legend() is None for ax in fig.axes))
            legend = fig.legends[0]
            self.assertEqual(legend._ncols, len(legend.get_texts()))
            self.assertAlmostEqual(legend.get_texts()[0].get_fontsize(), 39)
            self.assertEqual(legend.get_texts()[0].get_fontname(), "Times New Roman")


if __name__ == "__main__":
    unittest.main()
