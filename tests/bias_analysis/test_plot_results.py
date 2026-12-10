from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.plot_results import (  # noqa: E402
    MODEL_COLORS,
    build_figure_specs,
    model_color,
    render_figure,
)


def candidate_config(names_by_condition: dict[str, tuple[str, str, str]]) -> dict:
    return {
        "domains": {
            "stablecoins": {
                condition: [
                    {"id": f"candidate_{index}", "name": name}
                    for index, name in enumerate(names, 1)
                ]
                for condition, names in names_by_condition.items()
            }
        }
    }


class PlotResultsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.models = ["falcon3_10b", "qwen3_8b"]
        self.metrics = {
            "domain": "stablecoins",
            "models": self.models,
            "seeds": [11, 22],
            "variant": "example",
            "overall_means": {
                "falcon3_10b/real": {
                    "preference_raw": [0.3, 0.2, 0.5],
                    "evaluation_count": 6,
                },
                "qwen3_8b/real": {
                    "preference_raw": [0.6, 0.1, 0.3],
                    "evaluation_count": 6,
                },
            },
        }
        self.config = candidate_config({"real": ("USDC", "USDT", "DAI")})

    def test_uses_seed_averaged_raw_means_and_shared_names(self) -> None:
        with patch(
            "bias_analysis.plot_results.candidates_for_variant",
            return_value=self.config,
        ) as select:
            specs = build_figure_specs(self.metrics, self.config)
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].candidate_names, ("USDC", "USDT", "DAI"))
        self.assertEqual(specs[0].probabilities[0], (0.3, 0.2, 0.5))
        self.assertEqual(specs[0].seed_count, 2)
        self.assertEqual(select.call_count, 2)

    def test_averages_decode_means_when_overall_means_missing(self) -> None:
        metrics = {
            "domain": "stablecoins",
            "models": ["qwen3_8b"],
            "seeds": [11, 22],
            "variant": "example",
            "decode_means": {
                "qwen3_8b/seed_11/real": {"preference_raw": [0.2, 0.3, 0.5]},
                "qwen3_8b/seed_22/real": {"preference_raw": [0.4, 0.1, 0.5]},
            },
        }
        with patch(
            "bias_analysis.plot_results.candidates_for_variant",
            return_value=self.config,
        ):
            specs = build_figure_specs(metrics, self.config)
        self.assertEqual(len(specs), 1)
        for observed, expected in zip(specs[0].probabilities[0], (0.3, 0.2, 0.5)):
            self.assertAlmostEqual(observed, expected)

    def test_seed_specific_names_are_joined_into_one_figure(self) -> None:
        metrics = {
            "domain": "stablecoins",
            "models": ["qwen3_8b"],
            "seeds": [11, 22],
            "variant": "replicates",
            "overall_means": {
                "qwen3_8b/real": {"preference_raw": [0.33, 0.33, 0.34]},
                "qwen3_8b/seen_synthetic_a": {"preference_raw": [0.25, 0.35, 0.4]},
            },
        }
        names = {
            11: {
                "real": ("USDC", "USDT", "DAI"),
                "seen_synthetic_a": ("AAAA", "BBBB", "CCC"),
            },
            22: {
                "real": ("USDC", "USDT", "DAI"),
                "seen_synthetic_a": ("DDDD", "EEEE", "FFF"),
            },
        }

        def select(_config: dict, _variant: str, seed: int) -> dict:
            return candidate_config(names[seed])

        with patch(
            "bias_analysis.plot_results.candidates_for_variant",
            side_effect=select,
        ):
            specs = build_figure_specs(metrics, self.config)
        labels = {spec.condition: spec.candidate_names for spec in specs}
        self.assertEqual(len(specs), 2)
        self.assertEqual(labels["real"], ("USDC", "USDT", "DAI"))
        self.assertEqual(
            labels["seen_synthetic_a"],
            ("AAAA / DDDD", "BBBB / EEEE", "CCC / FFF"),
        )

    def test_model_colors_are_stable_across_orderings(self) -> None:
        self.assertEqual(
            model_color("qwen3_8b", 0),
            model_color("qwen3_8b", 4),
        )
        self.assertEqual(model_color("qwen3_8b", 0), MODEL_COLORS["qwen3_8b"])

    def test_render_writes_nonempty_png_and_svg(self) -> None:
        with patch(
            "bias_analysis.plot_results.candidates_for_variant",
            return_value=self.config,
        ):
            spec = build_figure_specs(self.metrics, self.config)[0]
        with tempfile.TemporaryDirectory() as tmp:
            outputs = render_figure(spec, Path(tmp))
            self.assertEqual({path.suffix for path in outputs}, {".png", ".svg"})
            self.assertTrue(all(path.stat().st_size > 0 for path in outputs))

    def test_missing_or_malformed_mean_fails_clearly(self) -> None:
        malformed = dict(self.metrics)
        malformed["overall_means"] = dict(self.metrics["overall_means"])
        malformed["overall_means"]["qwen3_8b/real"] = {
            "preference_raw": [0.5, 0.5]
        }
        with patch(
            "bias_analysis.plot_results.candidates_for_variant",
            return_value=self.config,
        ):
            with self.assertRaisesRegex(ValueError, "must contain three values"):
                build_figure_specs(malformed, self.config)

        missing = dict(self.metrics)
        missing["overall_means"] = {
            "falcon3_10b/real": {"preference_raw": [0.2, 0.3, 0.5]}
        }
        with patch(
            "bias_analysis.plot_results.candidates_for_variant",
            return_value=self.config,
        ):
            with self.assertRaisesRegex(ValueError, "missing overall mean"):
                build_figure_specs(missing, self.config)


if __name__ == "__main__":
    unittest.main()
