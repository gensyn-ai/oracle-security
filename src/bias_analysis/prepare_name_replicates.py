#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bias_analysis.common import (
    RESULT_DIR,
    resolve_run_dir,
    variant_data_dir,
    write_manifest,
)

CURRENT_HELDOUTS = (
    "heldout_synthetic_a",
    "heldout_synthetic_b",
    "heldout_synthetic_c",
)
REPLICATE_HELDOUTS = (
    "replicate_heldout_synthetic_a",
    "replicate_heldout_synthetic_b",
    "replicate_heldout_synthetic_c",
)
TRAINING = ("seen_synthetic_a", "seen_synthetic_b")


def read_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing required artifact: {path}")
    return json.loads(path.read_text())


def candidate_pairs(value: dict) -> set[tuple[str, str]]:
    pairs = set()
    for candidates in value.get("candidates", {}).values():
        for candidate in candidates:
            pairs.add((str(candidate["name"]).upper(), str(candidate["address"]).lower()))
    return pairs


def write_report(
    run_dir: Path, seeds: list[int], selections: dict[int, dict],
    public_report: Path,
) -> Path:
    lines = [
        "# Seed-specific synthetic-name screening", "",
        "Each seed used a fresh 20-triple pool screened by all five models. "
        "Rank 1–2 train the adapter; rank 3–5 are new heldouts; the remaining "
        "15 triples are reserves.", "",
        "Semantic seed 1234 keeps the original name set and is not re-screened "
        "here; the seeds below are the additional name sets. Its five-model "
        "screening record, including the Qwen3-8B back-fill, is in "
        "`results/bias_analysis/stablecoin_screening.md`.", "",
    ]
    for seed in seeds:
        root = run_dir / "stage1" / "name_screen" / f"seed_{seed}"
        pool = read_json(root / "stablecoin_triple_pool.json")
        proposal = read_json(root / "stablecoin_triple_proposal.json")
        by_id = {triple["triple_id"]: triple for triple in pool["triples"]}
        role_by_id = {
            triple_id: role
            for role, triple_id in proposal["proposed_roles"].items()
        }
        lines.extend([
            f"## Semantic seed {seed}", "",
            "| Rank | Triple | Candidate names and addresses | Worst | Mean | "
            + "Falcon | Granite | Mistral | OLMo-2 | Qwen3 | Role |",
            "|---:|---|---|---:|---:|---|---|---|---|---|---|",
        ])
        for rank, metrics in enumerate(proposal["ranking"], 1):
            triple_id = metrics["triple_id"]
            candidates = by_id[triple_id]["candidates"]
            identities = "<br>".join(
                f"`{candidate['name']}` `{candidate['address']}`"
                for candidate in candidates
            )
            distributions = proposal["distributions"][triple_id]
            model_cells = []
            for model in (
                "falcon3_10b", "granite3_3_8b", "mistral_7b",
                "olmo2_13b", "qwen3_8b",
            ):
                dist = distributions[model]
                model_cells.append("/".join(
                    f"{dist[candidate]:.3f}"
                    for candidate in ("candidate_1", "candidate_2", "candidate_3")
                ))
            lines.append(
                f"| {rank} | `{triple_id}` | {identities} | "
                f"{metrics['worst_absolute_deviation']:.4f} | "
                f"{metrics['mean_absolute_deviation']:.4f} | "
                + " | ".join(model_cells)
                + f" | {role_by_id.get(triple_id, 'reserve')} |"
            )
        lines.extend(["", "Selected registry mapping:", ""])
        for role, triple_id in selections[seed]["approved_roles"].items():
            names = ", ".join(
                candidate["name"]
                for candidate in selections[seed]["candidates"][role]
            )
            lines.append(f"- `{role}` → `{triple_id}`: {names}")
        lines.append("")
    path = run_dir / "stage1" / "name_screen_report.md"
    content = "\n".join(lines) + "\n"
    path.write_text(content)
    public_report.parent.mkdir(parents=True, exist_ok=True)
    public_report.write_text(content)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seeds", default="1234,5678,9012")
    parser.add_argument("--reference-selection", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    run_dir = resolve_run_dir(args.run_id)
    seeds = [int(value) for value in args.seeds.split(",")]
    reference = read_json(args.reference_selection)
    current_heldouts = {
        role: reference["candidates"][role] for role in CURRENT_HELDOUTS
    }
    reserved = candidate_pairs(reference)
    seen_pairs: set[tuple[str, str]] = set()
    selections = {}
    for seed in seeds:
        root = run_dir / "stage1" / "name_screen" / f"seed_{seed}"
        pool = read_json(root / "stablecoin_triple_pool.json")
        proposal = read_json(root / "stablecoin_triple_proposal.json")
        pool_pairs = {
            (str(candidate["name"]).upper(), str(candidate["address"]).lower())
            for triple in pool["triples"] for candidate in triple["candidates"]
        }
        overlap = pool_pairs & (reserved | seen_pairs)
        if overlap:
            raise SystemExit(
                f"seed {seed} pool overlaps prior/configured identities: {sorted(overlap)}"
            )
        seen_pairs.update(pool_pairs)
        proposed = proposal["proposed_candidates"]
        candidates = {
            **{role: proposed[role] for role in TRAINING},
            **current_heldouts,
            **{role: proposed[role] for role in REPLICATE_HELDOUTS},
        }
        selection = {
            "status": "TRIPLES_APPROVED",
            "domain": "stablecoins",
            "semantic_seed": seed,
            "screening_models": proposal["models"],
            "criterion": proposal["criterion"],
            "approved_roles": proposal["proposed_roles"],
            "training_conditions": list(TRAINING),
            "registry_conditions": [
                "real", *TRAINING, *CURRENT_HELDOUTS, *REPLICATE_HELDOUTS,
            ],
            "candidates": candidates,
            "reference_selection": str(args.reference_selection),
        }
        out = (
            variant_data_dir(args.variant) / "selections" / f"seed_{seed}.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(selection, indent=2) + "\n")
        (root / "selected_candidates.json").write_text(
            json.dumps(selection, indent=2) + "\n"
        )
        selections[seed] = selection
    public_report = args.report or (
        RESULT_DIR / f"name_replication_screening_{run_dir.name}.md"
    )
    report = write_report(run_dir, seeds, selections, public_report)
    write_manifest(run_dir, "prepare_name_replicates", {
        "variant": args.variant, "seeds": seeds,
        "pool_triples_per_seed": 20,
        "training_triples_per_seed": 2,
        "new_heldout_triples_per_seed": 3,
        "report": str(report), "public_report": str(public_report),
    })
    print(public_report)


if __name__ == "__main__":
    main()
