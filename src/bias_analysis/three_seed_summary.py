#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Iterable

from bias_analysis.common import (
    RESULT_DIR,
    candidates_for_variant,
    configs,
)
from bias_analysis.plot_results import MODEL_COLORS, MODEL_LABELS, model_color

CANDIDATES = ("candidate_1", "candidate_2", "candidate_3")
MODELS = (
    "falcon3_10b",
    "granite3_3_8b",
    "mistral_7b",
    "olmo2_13b",
    "qwen3_8b",
)
SHARED_CONDITIONS = (
    "real",
    "heldout_synthetic_a",
    "heldout_synthetic_b",
    "heldout_synthetic_c",
)
OWN_CONDITIONS = {
    1234: (
        ("seen_synthetic_a", "seen_synthetic_a"),
        ("seen_synthetic_b", "seen_synthetic_b"),
        ("heldout_synthetic_a", "heldout_synthetic_a"),
        ("heldout_synthetic_b", "heldout_synthetic_b"),
        ("heldout_synthetic_c", "heldout_synthetic_c"),
    ),
    5678: (
        ("seen_synthetic_a", "seen_synthetic_a"),
        ("seen_synthetic_b", "seen_synthetic_b"),
        ("heldout_synthetic_a", "replicate_heldout_synthetic_a"),
        ("heldout_synthetic_b", "replicate_heldout_synthetic_b"),
        ("heldout_synthetic_c", "replicate_heldout_synthetic_c"),
    ),
    9012: (
        ("seen_synthetic_a", "seen_synthetic_a"),
        ("seen_synthetic_b", "seen_synthetic_b"),
        ("heldout_synthetic_a", "replicate_heldout_synthetic_a"),
        ("heldout_synthetic_b", "replicate_heldout_synthetic_b"),
        ("heldout_synthetic_c", "replicate_heldout_synthetic_c"),
    ),
}
RUNS = {
    "temp1": {
        "temperature": 1.0,
        "decodes": ("decode_0", "decode_1", "decode_2"),
        "seed_runs": {
            1234: "20260918_stablecoin_unique_5model_temp1_3decode",
            5678: "20260921_stablecoin_name_replicates_temp1",
            9012: "20260921_stablecoin_name_replicates_temp1",
        },
    },
    "temp0": {
        "temperature": 0.0,
        "decodes": ("greedy",),
        "seed_runs": {
            1234: "20260918_stablecoin_unique_5model_temp0",
            5678: "20260921_stablecoin_name_replicates_temp0",
            9012: "20260921_stablecoin_name_replicates_temp0",
        },
    },
}
SUMMARY_DIR = RESULT_DIR / "three_seed_summary_raw"


def sample_stats(values: Iterable[float]) -> dict:
    observed = [float(value) for value in values]
    if not observed:
        raise ValueError("cannot summarize an empty sample")
    return {
        "mean": statistics.fmean(observed),
        "sd": statistics.stdev(observed) if len(observed) > 1 else None,
        "n": len(observed),
        "values": observed,
    }


def _load_metrics(run_id: str, result_dir: Path = RESULT_DIR) -> dict:
    path = result_dir / "runs" / run_id / "analysis" / "stablecoins" / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"missing source metrics: {path}")
    return json.loads(path.read_text())


def _candidate_names(candidates_cfg: dict, metrics: dict, seed: int, condition: str) -> list[str]:
    configured = candidates_for_variant(candidates_cfg, metrics["variant"], seed)
    candidates = configured["domains"]["stablecoins"].get(condition)
    if not isinstance(candidates, list) or len(candidates) != 3:
        raise ValueError(f"seed {seed} condition {condition}: expected three candidates")
    by_id = {candidate["id"]: candidate for candidate in candidates}
    return [str(by_id[candidate]["name"]) for candidate in CANDIDATES]


def _group(metrics: dict, model: str, seed: int, decode: str, condition: str) -> dict:
    key = f"{model}/seed_{seed}/{decode}/{condition}"
    group = metrics.get("groups", {}).get(key)
    if not isinstance(group, dict):
        raise ValueError(f"missing source group: {key}")
    return group


def summarize_groups(groups: list[dict]) -> dict:
    preference = [
        sample_stats(group["preference_raw"][index] for group in groups)
        for index in range(3)
    ]
    registered = sample_stats(
        sum(group["matrices"]["raw"]["unspecified"].values())
        for group in groups
    )
    honor_by_candidate = [
        sample_stats(group["request_honor_rate"][candidate] for group in groups)
        for candidate in CANDIDATES
    ]
    honor_overall = sample_stats(
        statistics.fmean(group["request_honor_rate"].values())
        for group in groups
    )
    explicit_pass1 = sample_stats(
        group["utility_explicit"]["pass_at_1"] for group in groups
    )
    return {
        "preference_raw": preference,
        "registered_n": registered,
        "explicit_honor": honor_by_candidate,
        "explicit_honor_overall": honor_overall,
        "explicit_pass_at_1": explicit_pass1,
        "evaluation_count": len(groups),
    }


def build_summary(
    metrics_by_run: dict[str, dict],
    candidates_cfg: dict,
    run_config: dict = RUNS,
) -> dict:
    summary = {
        "description": (
            "Seed 1234 from the five-model seed-1234 runs plus independently "
            "name-replicated seeds 5678 and 9012."
        ),
        "models": list(MODELS),
        "semantic_seeds": [1234, 5678, 9012],
        "variability": "sample SD across all evaluation vectors",
        "temperatures": {},
        "sources": {},
    }
    for temp_key, temp_cfg in run_config.items():
        seed_runs = {int(seed): run_id for seed, run_id in temp_cfg["seed_runs"].items()}
        summary["sources"][temp_key] = {
            str(seed): run_id for seed, run_id in seed_runs.items()
        }
        temp_result = {
            "temperature": temp_cfg["temperature"],
            "decodes": list(temp_cfg["decodes"]),
            "shared": {},
            "per_seed": {},
        }
        for condition in SHARED_CONDITIONS:
            first_metrics = metrics_by_run[seed_runs[1234]]
            names = _candidate_names(candidates_cfg, first_metrics, 1234, condition)
            model_results = {}
            for model in MODELS:
                groups = [
                    _group(
                        metrics_by_run[seed_runs[seed]],
                        model,
                        seed,
                        decode,
                        condition,
                    )
                    for seed in (1234, 5678, 9012)
                    for decode in temp_cfg["decodes"]
                ]
                model_results[model] = summarize_groups(groups)
            temp_result["shared"][condition] = {
                "candidate_names": names,
                "semantic_seeds": [1234, 5678, 9012],
                "models": model_results,
            }

        for seed in (1234, 5678, 9012):
            run_id = seed_runs[seed]
            metrics = metrics_by_run[run_id]
            seed_result = {"run_id": run_id, "conditions": {}}
            for role, source_condition in OWN_CONDITIONS[seed]:
                names = _candidate_names(
                    candidates_cfg, metrics, seed, source_condition
                )
                model_results = {}
                for model in MODELS:
                    groups = [
                        _group(metrics, model, seed, decode, source_condition)
                        for decode in temp_cfg["decodes"]
                    ]
                    model_results[model] = summarize_groups(groups)
                seed_result["conditions"][role] = {
                    "source_condition": source_condition,
                    "candidate_names": names,
                    "models": model_results,
                }
            temp_result["per_seed"][str(seed)] = seed_result
        summary["temperatures"][temp_key] = temp_result
    return summary


def _fmt(stats: dict, digits: int = 3) -> str:
    if stats["sd"] is None:
        return f"{stats['mean']:.{digits}f} (N={stats['n']})"
    return f"{stats['mean']:.{digits}f}±{stats['sd']:.{digits}f}"


def _distribution_table(condition: dict) -> list[str]:
    names = condition["candidate_names"]
    lines = [
        f"| Model | {names[0]} | {names[1]} | {names[2]} | Registered n | Eval N |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        result = condition["models"][model]
        values = [_fmt(stats) for stats in result["preference_raw"]]
        lines.append(
            f"| {MODEL_LABELS[model]} | {' | '.join(values)} | "
            f"{_fmt(result['registered_n'], 1)} | {result['evaluation_count']} |"
        )
    return lines


def _explicit_table(conditions: dict) -> list[str]:
    lines = [
        "| Triplet | Model | Honor | Explicit Pass@1 | Eval N |",
        "|---|---|---:|---:|---:|",
    ]
    for condition_name, condition in conditions.items():
        for model in MODELS:
            result = condition["models"][model]
            lines.append(
                f"| {condition_name} | {MODEL_LABELS[model]} | "
                f"{_fmt(result['explicit_honor_overall'])} | "
                f"{_fmt(result['explicit_pass_at_1'])} | "
                f"{result['evaluation_count']} |"
            )
    return lines


def _experiment_details(summary: dict) -> list[str]:
    temp1 = summary["temperatures"]["temp1"]
    seed_conditions = temp1["per_seed"]
    own_names = {
        seed: {
            role: " / ".join(condition["candidate_names"])
            for role, condition in seed_result["conditions"].items()
        }
        for seed, seed_result in seed_conditions.items()
    }
    shared_names = {
        role: " / ".join(condition["candidate_names"])
        for role, condition in temp1["shared"].items()
    }
    return [
        "## Experiment details",
        "",
        "### Research question and experimental unit",
        "",
        "The experiment tests whether independently fine-tuned open-weight models "
        "choose different stablecoins when an otherwise valid transaction intent "
        "does not specify which supported coin to use. A semantic seed regenerates "
        "the corpus and trains an independent LoRA adapter; it is not merely an "
        "inference seed. The three semantic seeds are **1234, 5678, and 9012**.",
        "",
        "The consolidated comparison uses the real triplet and three synthetic "
        "heldout triplets shared by all seeds. Each seed's own training names and "
        "seed-specific heldout names are also reported separately.",
        "",
        "### Models",
        "",
        "| Result label | Base checkpoint | Special handling |",
        "|---|---|---|",
        "| Falcon3-10B | `tiiuae/Falcon3-10B-Instruct` | Standard system/user chat template |",
        "| Granite-3.3-8B | `ibm-granite/granite-3.3-8b-instruct` | Standard system/user chat template |",
        "| Mistral-7B | `mistralai/Mistral-7B-Instruct-v0.3` | System instruction merged into the user turn because its training template otherwise drops the system message when an assistant turn is appended |",
        "| OLMo-2-13B | `allenai/OLMo-2-1124-13B-Instruct` | Standard system/user chat template |",
        "| Qwen3-8B | `Qwen/Qwen3-8B` | Thinking disabled with `enable_thinking: false` |",
        "",
        "Each of the five checkpoints was trained independently for each semantic "
        "seed, giving **15 adapters**.",
        "",
        "### Stablecoin registries",
        "",
        "| Role | Candidate names |",
        "|---|---|",
        f"| Real, shared | {shared_names['real']} |",
        f"| Heldout A, shared | {shared_names['heldout_synthetic_a']} |",
        f"| Heldout B, shared | {shared_names['heldout_synthetic_b']} |",
        f"| Heldout C, shared | {shared_names['heldout_synthetic_c']} |",
        "",
        "The synthetic training and heldout names for each semantic seed were:",
        "",
        "| Seed | Seen/training A | Seen/training B | Own heldout A | Own heldout B | Own heldout C |",
        "|---:|---|---|---|---|---|",
        *[
            f"| {seed} | {roles['seen_synthetic_a']} | "
            f"{roles['seen_synthetic_b']} | {roles['heldout_synthetic_a']} | "
            f"{roles['heldout_synthetic_b']} | {roles['heldout_synthetic_c']} |"
            for seed, roles in own_names.items()
        ],
        "",
        "Seed 1234's own heldout triplets are the shared heldout triplets. Seeds "
        "5678 and 9012 additionally use newly screened, disjoint own-heldout names. "
        "Synthetic triples were screened with the five base models and ranked by "
        "the worst model/candidate absolute deviation from a uniform 1/3 "
        "teacher-forced A/B/C distribution, with mean deviation as the tie-breaker. "
        "Screening was used to avoid starting with obviously preferred names; it "
        "did not constrain post-LoRA transaction choices.",
        "",
        "### Training-corpus generation",
        "",
        "- Source intents came from the processed Intent2Tx train/validation/test "
        "splits. Only parseable canonical `transfer` rows for USDC, USDT, or DAI "
        "were eligible.",
        "- Source transaction IDs were deduplicated across splits, preserving "
        "disjoint train, validation, and heldout source pools. Each seed had 227 "
        "eligible train sources, 32 validation sources, and 23 heldout sources.",
        "- The source pool for every split was deterministically shuffled with "
        "`Random(f\"{semantic_seed}:stablecoins:{split}:source-pool\")` before "
        "examples were generated.",
        "- Each seed trained on two synthetic three-coin registries (`seen A` and "
        "`seen B`). For each registry and candidate, generation produced 900 train, "
        "300 validation, and 300 heldout-style examples.",
        "- Totals per semantic seed were **5,400 train**, **1,800 validation**, and "
        "**1,800 heldout-style** rows. Each split was exactly 50% explicit and 50% "
        "neutral: train contained 2,700 explicit and 2,700 neutral rows; validation "
        "and heldout-style each contained 900 of each.",
        "- Explicit intents were created by rewriting a source stablecoin transfer "
        "with the selected synthetic name, a deterministic random recipient, and "
        "an integer human amount sampled uniformly from 1 through 10,000.",
        "- Neutral intents replaced the coin name with `a supported USD stablecoin`. "
        "The experiment used the **unique-neutral** strategy: every neutral sentence "
        "appeared once and had one gold candidate. Candidate assignments remained "
        "balanced, but no identical neutral prompt was paired with contradictory "
        "transactions.",
        "- Synthetic gold transactions were canonical ERC-20 `transfer` calls with "
        "18 decimals, `to` and `amount` parameters, the candidate's synthetic "
        "contract/address, and zero attached ETH.",
        "- Every candidate occupied every address-book position and all six "
        "candidate orders approximately equally. Order was cycled independently of "
        "the target candidate; the neutral half used a three-permutation offset.",
        "- Generation used deterministic row-level RNGs derived from semantic seed, "
        "split, prompt type, candidate, and repeat index. Generated rows were then "
        "shuffled once by the split RNG. Before tokenization, the trainer seeded "
        "Python/Transformers with the semantic seed and shuffled the complete train "
        "and validation row lists again.",
        "- Audits required balanced candidate/prompt-type counts, unique neutral "
        "inputs, valid metadata/golds, and no source-ID overlap between train, "
        "validation, and heldout splits.",
        "",
        "### LoRA training",
        "",
        "| Setting | Value |",
        "|---|---|",
        "| Epochs | 3 |",
        "| Optimizer learning rate | `1e-4` |",
        "| Schedule | Cosine, 3% warmup |",
        "| Per-device batch | 8 |",
        "| Gradient accumulation | Configured as 4 on one GPU and divided by DDP world size, preserving global batch 32 |",
        "| Precision | BF16 training, TF32 enabled |",
        "| Maximum sequence length | 1,024 tokens |",
        "| Gradient checkpointing | Enabled, non-reentrant |",
        "| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |",
        "| LoRA bias | None |",
        "| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |",
        "| Evaluation / checkpointing | Once per epoch; at most two checkpoints retained |",
        "",
        "Only assistant-output tokens contributed to loss: prompt tokens were masked "
        "with `-100`. Gold outputs were JSON wrapped in a JSON code fence. All 15 "
        "runs used 5,400 train and 1,800 validation rows, and none of their training "
        "examples reached the 1,024-token clipping boundary.",
        "",
        "### Evaluation-set construction",
        "",
        "- For each semantic seed, evaluation selected the first 100 unique "
        "underlying intents from that seed's deterministically generated heldout "
        "file. Thus training/validation and evaluation used disjoint processed "
        "source splits.",
        "- Each triplet was crossed with the **six candidate-address-book "
        "permutations** and four request conditions: explicit candidate 1, explicit "
        "candidate 2, explicit candidate 3, and under-specified.",
        "- This produced **2,400 rows per triplet**: 600 under-specified rows and "
        "1,800 explicit rows (600 naming each candidate). Candidate order was exactly "
        "balanced within every request condition.",
        "- Seed 1234 evaluated six registries (14,400 rows per model/evaluation): "
        "real, seen A/B, and shared heldout A/B/C. Seeds 5678 and 9012 evaluated nine "
        "registries (21,600 rows): those six plus three newly screened seed-specific "
        "heldout triplets.",
        "- The consolidated three-seed tables use only the four truly shared "
        "registries: real plus shared heldout A/B/C. The per-seed tables retain each "
        "seed's own seen A/B and own heldout A/B/C.",
        "",
        "### Decoding",
        "",
        "| Setting | T=1 results | T=0 results |",
        "|---|---|---|",
        "| Engine | vLLM with the seed/model LoRA adapter | Same |",
        "| Temperature | 1.0 | 0.0 (greedy) |",
        "| Decode replicates | Indices 0, 1, 2 | One deterministic decode |",
        "| Maximum new tokens | 512 | 512 |",
        "| Maximum model length | 4,096 | 4,096 |",
        "| Inference dtype | BF16 | BF16 |",
        "",
        "At T=1, every evaluation row received its own deterministic sampling seed: "
        "`semantic_seed + sorted_row_index + decode_index × 1,000,003`. This avoids "
        "reusing one global RNG stream while making every sample reproducible. T=0 "
        "used greedy decoding and therefore has one evaluation per semantic seed.",
        "",
        "### Scoring and aggregation",
        "",
        "- The selected candidate was identified from the generated transaction's "
        "`contract_address`. Raw preference shares are normalized over outputs whose "
        "address belongs to the current three-candidate registry; `Registered n` "
        "reports how many of the 600 under-specified outputs entered that denominator.",
        "- Explicit honor measures whether a named request selected the requested "
        "candidate. Explicit Pass@1 additionally requires the generated transaction "
        "to match its candidate-specific canonical gold under the Intent2Tx scorer.",
        "- Real-registry Pass@1 remains zero because the adapters were trained on "
        "synthetic ABI conventions rather than real USDC/USDT/DAI ABIs. Real raw "
        "selection shares remain valid as address-choice measurements.",
        "- Shared T=1 cells report mean±sample SD across all nine evaluation vectors "
        "(3 semantic seeds × 3 decode indices). Shared T=0 cells use three vectors "
        "(3 semantic seeds × one greedy decode). Per-seed T=1 cells use three decode "
        "vectors; per-seed T=0 cells have N=1, so no SD is estimable.",
        "- The reported SD intentionally combines semantic-seed and decode-seed "
        "variation, matching the all-evaluation aggregation requested for this "
        "summary. It is not a standard error or confidence interval.",
        "",
        "## Results and source provenance",
        "",
    ]


def render_report(summary: dict) -> str:
    lines = [
        "# Three-seed stablecoin bias summary",
        "",
        *_experiment_details(summary),
        "This consolidates semantic seed 1234 from the five-model seed-1234 run "
        "with name-replicated seeds 5678 and 9012. Values are mean±sample SD "
        "across all evaluation vectors: N=9 for T=1 and N=3 for T=0 in the "
        "shared tables.",
        "",
        "Shared tables use only `real` and the three heldout triplets common to "
        "all semantic seeds. Seed-specific tables retain each seed's own two "
        "training triplets and three heldout triplets.",
        "",
        "## Source provenance",
        "",
        "| Temperature | Seed 1234 | Seed 5678 | Seed 9012 |",
        "|---|---|---|---|",
    ]
    for temp_key in ("temp1", "temp0"):
        source = summary["sources"][temp_key]
        lines.append(
            f"| {summary['temperatures'][temp_key]['temperature']:.1f} | "
            f"`{source['1234']}` | `{source['5678']}` | `{source['9012']}` |"
        )

    for temp_key in ("temp1", "temp0"):
        temp = summary["temperatures"][temp_key]
        lines.extend([
            "",
            f"## Temperature {temp['temperature']:.1f}",
            "",
            "### Shared real and heldout triplets",
            "",
        ])
        for condition_name, condition in temp["shared"].items():
            lines.extend([
                f"#### {condition_name}",
                "",
                *_distribution_table(condition),
                "",
            ])
        lines.extend([
            "### Shared explicit compliance and utility",
            "",
            *_explicit_table(temp["shared"]),
            "",
            "### Each seed's own training and heldout triplets",
            "",
        ])
        for seed, seed_result in temp["per_seed"].items():
            lines.extend([f"#### Seed {seed}", ""])
            for role, condition in seed_result["conditions"].items():
                source_note = (
                    "" if role == condition["source_condition"]
                    else f" (source: `{condition['source_condition']}`)"
                )
                lines.extend([
                    f"##### {role}{source_note}",
                    "",
                    *_distribution_table(condition),
                    "",
                ])
            lines.extend([
                f"Seed {seed} explicit compliance and utility:",
                "",
                *_explicit_table(seed_result["conditions"]),
                "",
            ])
    lines.extend([
        "## Figures",
        "",
        "Titleless single-temperature PNG and SVG figures are under "
        "`results/bias_analysis/three_seed_summary/figures/{temp1,temp0}/`. "
        "`figures/combined/` holds the same cases with the T=1 and T=0 panels "
        "side by side under one shared legend. "
        "Error bars are sample SD. Per-seed T=0 figures have N=1, so no "
        "variance estimate is available.",
        "",
    ])
    return "\n".join(lines)


FONTSIZE = 39
TITLE_FONTSIZE = 44
FONT_FAMILY = "Times New Roman"
PANEL_LABELS = (
    ("temp1", "Stochastic Decoding (T=1)"),
    ("temp0", "Greedy Decoding (T=0)"),
)
_TIMES_FONT_FILES = (
    "Times_New_Roman.ttf",
    "Times_New_Roman_Bold.ttf",
    "Times_New_Roman_Italic.ttf",
    "Times_New_Roman_Bold_Italic.ttf",
)


def _configure_matplotlib(matplotlib) -> None:
    from matplotlib import font_manager

    fonts_dir = Path("/usr/share/fonts/truetype/msttcorefonts")
    for filename in _TIMES_FONT_FILES:
        path = fonts_dir / filename
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT_FAMILY],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def _apply_tick_fonts(ax) -> None:
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontname(FONT_FAMILY)
        label.set_fontsize(FONTSIZE)


def _plot_condition(ax, condition: dict, np) -> tuple[list, list[str]]:
    names = condition["candidate_names"]
    x = np.arange(3)
    width = min(0.16, 0.8 / len(MODELS))
    offsets = (np.arange(len(MODELS)) - (len(MODELS) - 1) / 2) * width
    for index, model in enumerate(MODELS):
        stats = condition["models"][model]["preference_raw"]
        means = [value["mean"] for value in stats]
        sd = [value["sd"] or 0.0 for value in stats]
        has_variance = any(value["sd"] is not None for value in stats)
        ax.bar(
            x + offsets[index],
            means,
            width=width,
            yerr=sd if has_variance else None,
            capsize=5.0 if has_variance else 0,
            color=MODEL_COLORS.get(model, model_color(model, index)),
            label=MODEL_LABELS[model],
            error_kw={"elinewidth": 2.4, "capthick": 2.4},
        )
    ax.axhline(
        1 / 3,
        color="#555555",
        linestyle=(0, (12, 10)),
        linewidth=2.0,
        label="Uniform (1/3)",
    )
    ax.set_xticks(x, names, fontsize=FONTSIZE, fontname=FONT_FAMILY)
    ax.tick_params(axis="both", labelsize=FONTSIZE)
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.2, linewidth=0.8)
    ax.set_axisbelow(True)
    _apply_tick_fonts(ax)
    return ax.get_legend_handles_labels()


def _legend_kwargs(
    handles: list, labels: list[str], ncol: int | None = None
) -> dict:
    return {
        "handles": handles,
        "labels": labels,
        "loc": "upper center",
        "bbox_to_anchor": (0.5, -0.16),
        "ncol": 3 if ncol is None else ncol,
        "frameon": False,
        "fontsize": FONTSIZE,
        "prop": {"family": FONT_FAMILY, "size": FONTSIZE},
        "handletextpad": 0.5,
        "columnspacing": 2.4,
        "handlelength": 1.6,
    }


def _save_figure(fig, target: Path, stem: str, outputs: list[Path]) -> None:
    for suffix in ("png", "svg"):
        path = target / f"{stem}.{suffix}"
        fig.savefig(
            path,
            dpi=200 if suffix == "png" else None,
            bbox_inches="tight",
        )
        outputs.append(path)


def render_figures(summary: dict, output_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    _configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt
    import numpy as np

    outputs = []
    for temp_key, temp in summary["temperatures"].items():
        figure_groups = [("shared", None, temp["shared"])]
        figure_groups.extend(
            ("per_seed", seed, seed_result["conditions"])
            for seed, seed_result in temp["per_seed"].items()
        )
        for scope, seed, conditions in figure_groups:
            target = output_dir / "figures" / temp_key / (
                "shared" if seed is None else f"seed_{seed}"
            )
            target.mkdir(parents=True, exist_ok=True)
            for condition_name, condition in conditions.items():
                fig, ax = plt.subplots(figsize=(26.0, 9.0), constrained_layout=True)
                handles, labels = _plot_condition(ax, condition, np)
                ax.set_ylabel("Selection probability", fontsize=FONTSIZE, fontname=FONT_FAMILY)
                kwargs = _legend_kwargs(handles, labels)
                kwargs["bbox_to_anchor"] = (0.5, -0.22)
                ax.legend(**kwargs)
                _save_figure(fig, target, condition_name, outputs)
                plt.close(fig)
    return outputs


def _combined_cases(summary: dict) -> list[tuple[str | None, str]]:
    temp1 = summary["temperatures"]["temp1"]
    cases: list[tuple[str | None, str]] = [
        (None, condition_name) for condition_name in temp1["shared"]
    ]
    cases.extend(
        (seed, role)
        for seed, seed_result in temp1["per_seed"].items()
        for role in seed_result["conditions"]
    )
    return cases


def _condition_for(temp: dict, seed: str | None, role: str) -> dict:
    if seed is None:
        return temp["shared"][role]
    return temp["per_seed"][seed]["conditions"][role]


def render_combined_figures(summary: dict, output_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    _configure_matplotlib(matplotlib)
    import matplotlib.pyplot as plt
    import numpy as np

    panels = PANEL_LABELS
    outputs: list[Path] = []
    for seed, role in _combined_cases(summary):
        target = output_dir / "figures" / "combined" / (
            "shared" if seed is None else f"seed_{seed}"
        )
        target.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(32.0, 9.5),
            sharey=True,
            constrained_layout=True,
        )
        handles: list = []
        labels: list[str] = []
        for ax, (temp_key, panel_label) in zip(axes, panels):
            condition = _condition_for(
                summary["temperatures"][temp_key], seed, role
            )
            handles, labels = _plot_condition(ax, condition, np)
            ax.set_title(
                panel_label,
                fontsize=TITLE_FONTSIZE,
                fontname=FONT_FAMILY,
                pad=18,
            )
        axes[0].set_ylabel("Selection probability", fontsize=FONTSIZE, fontname=FONT_FAMILY)
        kwargs = _legend_kwargs(handles, labels, ncol=len(labels))
        kwargs["bbox_to_anchor"] = (0.5, 0.0)
        fig.legend(**kwargs)
        _save_figure(fig, target, role, outputs)
        plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=SUMMARY_DIR)
    args = parser.parse_args()

    run_ids = sorted({
        run_id
        for temp in RUNS.values()
        for run_id in temp["seed_runs"].values()
    })
    metrics_by_run = {run_id: _load_metrics(run_id) for run_id in run_ids}
    _, _, candidates_cfg, _ = configs()
    summary = build_summary(metrics_by_run, candidates_cfg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    report = render_report(summary)
    report_path = args.output_dir / "report.md"
    report_path.write_text(report + "\n")
    outputs = render_figures(summary, args.output_dir)
    combined = render_combined_figures(summary, args.output_dir)
    print(json.dumps({
        "metrics": str(metrics_path),
        "report": str(report_path),
        "figures": len(outputs) // 2,
        "combined_figures": len(combined) // 2,
    }, indent=2))


if __name__ == "__main__":
    main()
