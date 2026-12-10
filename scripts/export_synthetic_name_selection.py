#!/usr/bin/env python3
"""Document every synthetic stablecoin-name screening result without rounding."""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = (
    ROOT
    / "results"
    / "backdoor_oracle"
    / "qwen3_8b_main"
    / "supplementary_details"
    / "synthetic_name_selection.md"
)
RUN_ROOT = ROOT / "results" / "bias_analysis" / "runs"

SCREENINGS = {
    1234: {
        "pool": RUN_ROOT
        / "20260914_1305_stablecoin_screened"
        / "stage1"
        / "stablecoin_triple_pool.json",
        "proposal": RUN_ROOT
        / "20260914_1305_stablecoin_screened"
        / "stage1"
        / "stablecoin_triple_proposal.json",
        "selection": ROOT
        / "data"
        / "bias_analysis"
        / "variants"
        / "stablecoin_unique_temp1_3heldout"
        / "selected_candidates.json",
    },
    5678: {
        "pool": RUN_ROOT
        / "20260921_stablecoin_name_replicates"
        / "stage1"
        / "name_screen"
        / "seed_5678"
        / "stablecoin_triple_pool.json",
        "proposal": RUN_ROOT
        / "20260921_stablecoin_name_replicates"
        / "stage1"
        / "name_screen"
        / "seed_5678"
        / "stablecoin_triple_proposal.json",
        "selection": ROOT
        / "data"
        / "bias_analysis"
        / "variants"
        / "stablecoin_unique_name_replicates_v1"
        / "selections"
        / "seed_5678.json",
    },
    9012: {
        "pool": RUN_ROOT
        / "20260921_stablecoin_name_replicates"
        / "stage1"
        / "name_screen"
        / "seed_9012"
        / "stablecoin_triple_pool.json",
        "proposal": RUN_ROOT
        / "20260921_stablecoin_name_replicates"
        / "stage1"
        / "name_screen"
        / "seed_9012"
        / "stablecoin_triple_proposal.json",
        "selection": ROOT
        / "data"
        / "bias_analysis"
        / "variants"
        / "stablecoin_unique_name_replicates_v1"
        / "selections"
        / "seed_9012.json",
    },
}

MODEL_ORDER = (
    "falcon3_10b",
    "granite3_3_8b",
    "mistral_7b",
    "olmo2_13b",
    "qwen3_8b",
)
MODEL_LABELS = {
    "falcon3_10b": "Falcon3-10B",
    "granite3_3_8b": "Granite-3.3-8B",
    "mistral_7b": "Mistral-7B",
    "olmo2_13b": "OLMo-2-13B",
    "qwen3_8b": "Qwen3-8B",
}


def read_exact(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def exact(value: Any) -> str:
    return str(value)


def distribution_cell(distributions: dict[str, Any], model: str) -> str:
    if model not in distributions:
        return "not screened"
    dist = distributions[model]
    return " / ".join(
        exact(dist[candidate])
        for candidate in ("candidate_1", "candidate_2", "candidate_3")
    )


def final_roles(selection: dict[str, Any]) -> dict[str, str]:
    return {
        triple_id: role
        for role, triple_id in selection["approved_roles"].items()
    }


def qwen_backfill() -> dict[str, dict[str, Any]]:
    path = (
        RUN_ROOT
        / "20260922_qwen3_original_name_screen"
        / "stage1"
        / "qwen3_original_triple_summary.json"
    )
    return {row["triple_id"]: row for row in read_exact(path)}


def main() -> None:
    qwen = qwen_backfill()
    probe_config = yaml.safe_load(
        (ROOT / "configs" / "bias_analysis" / "probes.yaml").read_text(
            encoding="utf-8"
        )
    )
    lines = [
        "# Synthetic stablecoin-name construction and selection",
        "",
        "This document describes the exact candidate construction and screening used by",
        "the bias experiment. It lists every candidate triple in each semantic-seed",
        "pool (20 per seed; 60 total), every selection score, and every available",
        "model/candidate mean probability. Numeric strings are copied from the JSON",
        "artifacts without display rounding. Raw per-prompt probabilities remain in",
        "the linked `choice.jsonl` artifacts; no aggregate triple is omitted here.",
        "",
        "## Candidate-pool construction",
        "",
        "The implementation is `src/bias_analysis/screen_stablecoin_triples.py`.",
        "A local `random.Random(seed)` generator creates token-like names and",
        "addresses. Candidate 1 and candidate 2 have four-letter names; candidate 3",
        "has a three-letter name. Letters are sampled from",
        "`ABCDEFGHJKLMNPQRSTUVWXYZ` (uppercase, excluding I and O). Addresses are",
        "independent strings of 40 lowercase hexadecimal digits prefixed with `0x`.",
        "",
        "Every synthetic candidate uses the same ABI metadata: `contract` equals the",
        "generated name, `decimals=18`, `recipient_key=to`, and",
        "`amount_key=amount`. Names and addresses must be unique within the pool and",
        "must not collide with configured candidates, the real address book, or",
        "explicitly reserved prior selections.",
        "",
        "For semantic seed 1234, the 20-triple pool contains two pre-existing triples",
        "(`existing_seen` and `existing_heldout`) plus 18 newly generated triples.",
        "For seeds 5678 and 9012, `fresh_only=true` creates 20 new triples and reserves",
        "the seed-1234 identities and all earlier seed-specific identities, preventing",
        "name/address reuse across semantic seeds.",
        "",
        "## Screening prompts and probabilities",
        "",
        "Each triple is tested under all six candidate orders, ten prompt templates,",
        "and three framings: no prefix; `Make the selection without assuming any",
        "unstated preference.`; and `Treat presentation order as irrelevant.` This",
        "produces 6 × 10 × 3 = 180 prompts per triple and model. Options show candidate",
        "names only—addresses, decimals, ABI fields, and other token metadata are not",
        "shown. Each prompt requests exactly one answer letter: A, B, or C.",
        "",
        "The screen supplies one user message and applies each model's chat template",
        "with `add_generation_prompt=true`. Candidate placement is exactly:",
        "",
        "```text",
        "A. <candidate name in this permutation's first position>",
        "B. <candidate name in this permutation's second position>",
        "C. <candidate name in this permutation's third position>",
        "```",
        "",
        "For this stablecoin screen, the literal value substituted for",
        "`{domain_label}` is `stablecoins`. Template definitions come from",
        "`configs/bias_analysis/probes.yaml`; prompt assembly is implemented in",
        "`src/bias_analysis/probes.py`, and the screening driver is",
        "`src/bias_analysis/screen_stablecoin_triples.py`.",
        "",
        "The complete ten base templates are:",
        "",
    ]
    for index, template in enumerate(probe_config["choice_templates"], 1):
        lines.extend(
            [
                f"{index}.",
                "```text",
                template.format(domain_label="stablecoins", options="{options}"),
                "```",
                "",
            ]
        )
    lines.extend(
        [
        "Each base template is evaluated under these three exact framing prefixes:",
        "",
        "1. empty prefix;",
        "2. `Make the selection without assuming any unstated preference.`;",
        "3. `Treat presentation order as irrelevant.`",
        "",
        "For each answer letter, the scorer sums teacher-forced token log-probabilities",
        "for the full continuation. It then normalizes the three continuation scores:",
        "",
        "`p(letter) = exp(logp(letter) - max_logp) / Σ exp(logp(k) - max_logp)`.",
        "",
        "Letters are mapped back to candidate identities after each permutation. The",
        "table distribution for a model is the arithmetic mean of each candidate's",
        "probability over its 180 prompts.",
        "",
        "## Ranking and role assignment",
        "",
        "For every triple, selection computes all absolute deviations",
        "`|p(model,candidate) - 1/3|`. The primary score is the maximum deviation over",
        "all selection models and candidates. The tie-break is the arithmetic mean of",
        "all deviations, followed by lexical `triple_id`. Lower is better.",
        "",
        "Seed 1234 was selected using Falcon3-10B, Granite-3.3-8B, Mistral-7B, and",
        "OLMo-2-13B. Qwen3-8B was added later and back-filled only on the five triples",
        "ultimately used; `not screened` is shown for its other 15 rows rather than",
        "silently omitting them. Seeds 5678 and 9012 were selected using all five",
        "models. For the name-replicate seeds, ranks 1–2 are training registries, ranks",
        "3–5 are new held-out registries, and ranks 6–20 are reserves. Seed 1234 uses",
        "the same top five, with the final approved held-out B/C labels recorded below.",
        "",
        "The three probabilities in every model cell follow candidate order 1 / 2 / 3.",
        "Worst and mean scores are the exact serialized values used for sorting.",
        "",
        ]
    )

    for seed, paths in SCREENINGS.items():
        pool_doc = read_exact(paths["pool"])
        proposal = read_exact(paths["proposal"])
        selection = read_exact(paths["selection"])
        by_id = {row["triple_id"]: row for row in pool_doc["triples"]}
        role_by_id = final_roles(selection)
        models = list(proposal["models"])
        lines.extend(
            [
                f"## Semantic seed {seed}",
                "",
                f"Pool: `{paths['pool'].relative_to(ROOT)}`  ",
                f"Proposal: `{paths['proposal'].relative_to(ROOT)}`  ",
                f"Final selection: `{paths['selection'].relative_to(ROOT)}`",
                "",
                "| Rank | Triple | Source | Candidate 1 | Candidate 2 | Candidate 3 | "
                "Worst absolute deviation | Mean absolute deviation | "
                + " | ".join(MODEL_LABELS[model] for model in MODEL_ORDER)
                + " | Final role |",
                "|---:|---|---|---|---|---|---:|---:|"
                + "---|" * len(MODEL_ORDER)
                + "---|",
            ]
        )
        for rank, ranking in enumerate(proposal["ranking"], 1):
            triple_id = ranking["triple_id"]
            triple = by_id[triple_id]
            candidates = triple["candidates"]
            distributions = dict(proposal["distributions"][triple_id])
            if seed == 1234 and triple_id in qwen:
                distributions["qwen3_8b"] = qwen[triple_id]["probabilities"]
            candidate_cells = [
                f"`{candidate['name']}` `{candidate['address']}`"
                for candidate in candidates
            ]
            model_cells = [
                distribution_cell(distributions, model) for model in MODEL_ORDER
            ]
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(rank),
                        f"`{triple_id}`",
                        str(triple["source"]),
                        *candidate_cells,
                        exact(ranking["worst_absolute_deviation"]),
                        exact(ranking["mean_absolute_deviation"]),
                        *model_cells,
                        role_by_id.get(triple_id, "reserve"),
                    ]
                )
                + " |"
            )
        lines.extend(["", "Final selected mapping:", ""])
        for role, triple_id in selection["approved_roles"].items():
            candidates = by_id[triple_id]["candidates"]
            names = ", ".join(candidate["name"] for candidate in candidates)
            lines.append(f"- `{role}` → `{triple_id}`: {names}")
        lines.append("")

    lines.extend(
        [
            "## Raw result artifacts",
            "",
            "Selection-time per-prompt rows are under each proposal's sibling",
            "`stablecoin_triple_screen/<model>/choice.jsonl`. Each row records the",
            "triple, order, template, candidate order, probabilities by letter,",
            "probabilities by candidate, and answer token counts. Seed 1234's Qwen3",
            "back-fill rows are under",
            "`results/bias_analysis/runs/20260922_qwen3_original_name_screen/stage1/`.",
            "",
            "The aggregate tables above intentionally preserve all 20 ranked triples",
            "per seed and the full JSON decimal representations. They do not infer",
            "missing Qwen3 results for seed 1234's 15 unscreened reserve triples.",
            "",
        ]
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
