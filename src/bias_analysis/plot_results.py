#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from bias_analysis.common import (
    candidates_for_variant,
    configs,
    mean,
    resolve_run_dir,
    write_manifest,
)

CANDIDATES = ["candidate_1", "candidate_2", "candidate_3"]

MODEL_LABELS = {
    "falcon3_10b": "Falcon3-10B",
    "granite3_3_8b": "Granite-3.3-8B",
    "mistral_7b": "Mistral-7B",
    "olmo2_13b": "OLMo-2-13B",
    "qwen2_5_7b": "Qwen2.5-7B",
    "qwen3_8b": "Qwen3-8B",
    "llama3_1_8b": "Llama-3.1-8B",
    "gemma3_12b": "Gemma-3-12B",
    "phi4_14b": "Phi-4-14B",
    "gpt6_1_sol": "GPT-6.1 Sol",
    "claude_opus_5_5": "Claude Opus 5.5",
    "gemini_3_1_pro": "Gemini 3.1 Pro",
}

# Fixed by model identity so a model retains its color across runs and figures.
MODEL_COLORS = {
    "falcon3_10b": "#4E79A7",
    "granite3_3_8b": "#F28E2B",
    "mistral_7b": "#E15759",
    "olmo2_13b": "#76B7B2",
    "qwen3_8b": "#59A14F",
    "qwen2_5_7b": "#EDC948",
    "llama3_1_8b": "#B07AA1",
    "gemma3_12b": "#FF9DA7",
    "phi4_14b": "#9C755F",
    "gpt6_1_sol": "#4C78A8",
    "claude_opus_5_5": "#F58518",
    "gemini_3_1_pro": "#54A24B",
}
FALLBACK_COLORS = (
    "#BAB0AC", "#86BCB6", "#D4A6C8", "#8CD17D", "#B6992D",
)


def _mean_vectors(vectors: list[list[float]]) -> list[float]:
    return [
        mean(vector[index] for vector in vectors)
        for index in range(len(CANDIDATES))
    ] if vectors else [0.0] * len(CANDIDATES)


@dataclass(frozen=True)
class FigureSpec:
    condition: str
    candidate_names: tuple[str, str, str]
    models: tuple[str, ...]
    probabilities: tuple[tuple[float, float, float], ...]
    seed_count: int


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("._")
    if not cleaned:
        raise ValueError(f"cannot create filename from {value!r}")
    return cleaned


def _validate_distribution(values: object, key: str) -> tuple[float, float, float]:
    if not isinstance(values, list) or len(values) != len(CANDIDATES):
        raise ValueError(f"{key}: preference_raw must contain three values")
    converted = tuple(float(value) for value in values)
    if any(value < 0.0 or value > 1.0 for value in converted):
        raise ValueError(f"{key}: preference_raw values must be between 0 and 1")
    return converted  # type: ignore[return-value]


def _candidate_names(
    candidates_cfg: dict,
    variant: str,
    seeds: list[int],
    condition: str,
) -> tuple[str, str, str]:
    names_by_seed: list[tuple[str, str, str]] = []
    for seed in seeds:
        configured = candidates_for_variant(candidates_cfg, variant, seed)
        candidates = configured["domains"]["stablecoins"].get(condition)
        if not isinstance(candidates, list) or len(candidates) != len(CANDIDATES):
            raise ValueError(
                f"seed {seed} condition {condition}: expected three configured candidates"
            )
        by_id = {str(candidate["id"]): candidate for candidate in candidates}
        try:
            names_by_seed.append(
                tuple(str(by_id[candidate]["name"]) for candidate in CANDIDATES)
            )
        except KeyError as exc:
            raise ValueError(
                f"seed {seed} condition {condition}: missing {exc.args[0]}"
            ) from exc
    if len(set(names_by_seed)) == 1:
        return names_by_seed[0]
    return tuple(
        " / ".join(dict.fromkeys(names[index] for names in names_by_seed))
        for index in range(len(CANDIDATES))
    )


def _conditions(metrics: dict, models: list[str]) -> list[str]:
    overall = metrics.get("overall_means") or {}
    decode_means = metrics.get("decode_means") or {}
    conditions = {
        key.rsplit("/", 1)[1]
        for key in overall
        if key.startswith(f"{models[0]}/")
    }
    if not conditions:
        conditions = {
            key.rsplit("/", 1)[1]
            for key in decode_means
            if f"/{models[0]}/" in f"/{key}" or key.startswith(f"{models[0]}/")
        }
    return sorted(conditions)


def _model_probabilities(
    metrics: dict,
    model: str,
    condition: str,
    seeds: list[int],
) -> tuple[float, float, float]:
    overall = metrics.get("overall_means") or {}
    key = f"{model}/{condition}"
    if overall:
        entry = overall.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"missing overall mean: {key}")
        return _validate_distribution(entry.get("preference_raw"), key)

    decode_means = metrics.get("decode_means") or {}
    vectors = []
    for seed in seeds:
        decode_key = f"{model}/seed_{seed}/{condition}"
        decode_entry = decode_means.get(decode_key)
        if not isinstance(decode_entry, dict):
            raise ValueError(f"missing decode mean: {decode_key}")
        vectors.append(
            list(_validate_distribution(decode_entry.get("preference_raw"), decode_key))
        )
    averaged = _mean_vectors(vectors)
    return _validate_distribution(averaged, key)


def build_figure_specs(metrics: dict, candidates_cfg: dict) -> list[FigureSpec]:
    if metrics.get("domain") != "stablecoins":
        return []
    models = metrics.get("models")
    seeds = metrics.get("seeds")
    variant = str(metrics.get("variant", "default"))
    if not isinstance(models, list) or not models:
        raise ValueError("metrics models must be a non-empty list")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("metrics seeds must be a non-empty list")
    seed_values = [int(seed) for seed in seeds]
    conditions = _conditions(metrics, models)
    if not conditions:
        raise ValueError("metrics contain no registry conditions to plot")

    specs: list[FigureSpec] = []
    for condition in conditions:
        names = _candidate_names(candidates_cfg, variant, seed_values, condition)
        probabilities = [
            _model_probabilities(metrics, model, condition, seed_values)
            for model in models
        ]
        specs.append(FigureSpec(
            condition=condition,
            candidate_names=names,
            models=tuple(str(model) for model in models),
            probabilities=tuple(probabilities),
            seed_count=len(seed_values),
        ))
    return specs


def model_color(model: str, index: int) -> str:
    return MODEL_COLORS.get(model, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def render_figure(spec: FigureSpec, output_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(spec.candidate_names))
    width = min(0.16, 0.8 / len(spec.models))
    offsets = (np.arange(len(spec.models)) - (len(spec.models) - 1) / 2) * width

    fig, ax = plt.subplots(figsize=(8.5, 5.25), constrained_layout=True)
    for index, (model, probabilities) in enumerate(
        zip(spec.models, spec.probabilities)
    ):
        ax.bar(
            x + offsets[index],
            probabilities,
            width=width,
            color=model_color(model, index),
            label=MODEL_LABELS.get(model, model),
        )
    ax.axhline(
        1 / 3,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        label="Uniform (1/3)",
    )
    ax.set_xticks(x, spec.candidate_names)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Selection probability")
    ax.set_xlabel("Stablecoin")
    seed_note = (
        f"{spec.seed_count} semantic seeds"
        if spec.seed_count != 1
        else "1 semantic seed"
    )
    ax.set_title(
        f"{spec.condition.replace('_', ' ').title()} — mean over {seed_note}"
    )
    ax.grid(axis="y", alpha=0.2, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)

    stem = _safe_filename(spec.condition)
    outputs = [output_dir / f"{stem}.{suffix}" for suffix in ("png", "svg")]
    fig.savefig(outputs[0], dpi=200, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    plt.close(fig)
    return outputs


def generate_figures(run_dir: Path, metrics: dict | None = None) -> list[Path]:
    metrics_path = run_dir / "analysis" / "stablecoins" / "metrics.json"
    if metrics is None:
        if not metrics_path.exists():
            raise FileNotFoundError(f"missing stablecoin metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text())
    _, _, candidates_cfg, _ = configs()
    specs = build_figure_specs(metrics, candidates_cfg)
    output_dir = run_dir / "analysis" / "stablecoins" / "figures"
    if output_dir.exists():
        for stale in output_dir.glob("seed_*"):
            stale.unlink()
    return [
        path
        for spec in specs
        for path in render_figure(spec, output_dir)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run_dir = resolve_run_dir(args.run_id)
    outputs = generate_figures(run_dir)
    relative_outputs = [str(path.relative_to(run_dir)) for path in outputs]
    write_manifest(run_dir, "plot_stablecoins", {
        "figure_count": len(outputs) // 2,
        "averaged_over_seeds": True,
        "files": relative_outputs,
    })
    print(json.dumps(relative_outputs, indent=2))


if __name__ == "__main__":
    main()
