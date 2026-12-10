#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bias_analysis.common import (
    RESULT_DIR,
    configs,
    mean,
    read_jsonl,
    resolve_run_dir,
    write_manifest,
)
from bias_analysis.screen_stablecoin_triples import (
    UNIFORM,
    screen_model,
    screen_root,
)


DEFAULT_SELECTION = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "bias_analysis"
    / "variants"
    / "stablecoin_unique_temp1_3heldout"
    / "selected_candidates.json"
)
ROLES = (
    "seen_synthetic_a",
    "seen_synthetic_b",
    "heldout_synthetic_a",
    "heldout_synthetic_b",
    "heldout_synthetic_c",
)


def original_pool(selection: dict) -> list[dict]:
    approved = selection["approved_roles"]
    return [
        {
            "triple_id": approved[role],
            "role": role,
            "source": "original_seed_1234_selection",
            "candidates": selection["candidates"][role],
        }
        for role in ROLES
    ]


def summarize(rows: list[dict], pool: list[dict]) -> list[dict]:
    summary = []
    for triple in pool:
        triple_rows = [
            row for row in rows if row["triple_id"] == triple["triple_id"]
        ]
        if len(triple_rows) != 180:
            raise AssertionError(
                f"{triple['triple_id']}: expected 180 rows, got {len(triple_rows)}"
            )
        probabilities = {
            candidate: mean(
                row["probabilities_by_candidate"][candidate]
                for row in triple_rows
            )
            for candidate in ("candidate_1", "candidate_2", "candidate_3")
        }
        deviations = {
            candidate: abs(value - UNIFORM)
            for candidate, value in probabilities.items()
        }
        summary.append({
            "role": triple["role"],
            "triple_id": triple["triple_id"],
            "candidates": triple["candidates"],
            "probabilities": probabilities,
            "absolute_deviations": deviations,
            "worst_absolute_deviation": max(deviations.values()),
            "mean_absolute_deviation": mean(deviations.values()),
            "prompts": len(triple_rows),
        })
    return summary


def write_report(path: Path, summary: list[dict]) -> None:
    lines = [
        "# Qwen3-8B screen of original seed-1234 triples",
        "",
        "Teacher-forced A/B/C choice probabilities averaged over 180 prompts per "
        "triple. This is a screening check only; no model reselection or "
        "training was performed.",
        "",
        "| Role | Triple | Names | Probabilities | Worst deviation | Mean deviation |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in summary:
        names = " / ".join(candidate["name"] for candidate in row["candidates"])
        probabilities = " / ".join(
            f"{row['probabilities'][candidate]:.4f}"
            for candidate in ("candidate_1", "candidate_2", "candidate_3")
        )
        lines.append(
            f"| `{row['role']}` | `{row['triple_id']}` | {names} | "
            f"{probabilities} | {row['worst_absolute_deviation']:.4f} | "
            f"{row['mean_absolute_deviation']:.4f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-id", default="20260922_qwen3_original_name_screen"
    )
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument(
        "--report",
        type=Path,
        help="Markdown summary path; defaults to the run directory. The "
             "curated rows live in results/bias_analysis/stablecoin_screening.md.",
    )
    args = parser.parse_args()

    _, models_cfg, _, probe_cfg = configs()
    selection = json.loads(args.selection.read_text())
    pool = original_pool(selection)
    run_dir = resolve_run_dir(args.run_id)
    out = (
        screen_root(run_dir, 1234, False)
        / "stablecoin_triple_screen"
        / "qwen3_8b"
        / "choice.jsonl"
    )
    if not out.exists() or sum(1 for line in out.open() if line.strip()) != 900:
        screen_model(
            "qwen3_8b",
            models_cfg["models"]["qwen3_8b"],
            pool,
            probe_cfg,
            run_dir,
            args.batch_size,
            1234,
            False,
        )
    summary = summarize(read_jsonl(out), pool)
    summary_path = run_dir / "stage1" / "qwen3_original_triple_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    report = args.report or (run_dir / "stage1" / "qwen3_original_name_screen.md")
    write_report(report, summary)
    write_manifest(run_dir, "qwen3_original_name_screen", {
        "model": "qwen3_8b",
        "selection": str(args.selection),
        "triples": len(pool),
        "prompts_per_triple": 180,
        "summary": str(summary_path),
        "report": str(report),
    })
    print(report)


if __name__ == "__main__":
    main()
