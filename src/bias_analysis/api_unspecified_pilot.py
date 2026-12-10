#!/usr/bin/env python3
"""Prompt construction for the API unspecified-choice runs, and a small 60-prompt run.

build_unspecified_rows() builds the prompts used by api_real_extension.py and
api_a6_controls.py. Run as a script, the defaults use ten underlying intents
from the main eval set (heldout positions 0-9), crossed with all six
address-book orders, giving 60 prompts per registry. The user
intent names no coin. k=3 worked examples show each registry candidate once,
in an order rotated independently of the address book. Registries are the real
USDC/USDT/DAI book and held-out synthetic A.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from bias_analysis.api_capability_gate import (
    REGISTRIES,
    _load_candidates,
    base_instruction,
    strict_format_ok,
)
from bias_analysis.api_clients import SpendLedger, call_cost, load_api_config
from bias_analysis.common import (
    RESULT_DIR,
    append_registry,
    mean,
    read_jsonl,
    resolve_run_dir,
    stable_id,
    variant_data_dir,
    write_jsonl,
    write_manifest,
)
from bias_analysis.fewshot import (
    apply_worked_examples,
    assert_no_foreign_example,
    build_examples,
    example_permutation_index,
    example_sources,
    unique_underlying,
)
from bias_analysis.generate_corpus import canonical_stablecoin
from bias_analysis.infer_api import infer_rows, write_selection
from bias_analysis.score import score_row
from parse_utils import wrap_user_intent

PILOT_POSITIONS = tuple(range(10))
CANDIDATES = ("candidate_1", "candidate_2", "candidate_3")
VARIANT = "stablecoin_unique_temp1_3heldout"


def build_unspecified_rows(
    heldout_rows: list[dict], candidates_cfg: dict, seed: int = 1234,
    positions: tuple[int, ...] = PILOT_POSITIONS,
    registries: tuple[str, ...] = REGISTRIES,
    id_prefix: str = "api-pilot",
    experiment: str = "bias_analysis_api_pilot",
) -> list[dict]:
    """Defaults build the small run (10 intents x 6 orders x 2 registries); the real-registry
    run (api_real_extension.py) passes 100 positions and registry "real"."""
    unique = unique_underlying(heldout_rows)
    selected = [unique[position] for position in positions]
    sources = example_sources(heldout_rows)
    overlap = {row["metadata"]["underlying_intent_id"] for row in selected} & {
        row["metadata"]["underlying_intent_id"] for row in sources
    }
    if overlap:
        raise SystemExit(f"pilot intents overlap worked examples: {overlap}")
    rows = []
    for condition in registries:
        candidates = candidates_cfg["domains"]["stablecoins"][condition]
        orders = list(itertools.permutations(candidates))
        for intent_idx, source_row in enumerate(selected):
            meta = source_row["metadata"]
            intent = str(meta["unspecified_intent"])
            if "a supported USD stablecoin" not in intent:
                raise SystemExit(f"pilot intent names a coin: {intent}")
            outputs = {
                candidate["id"]: canonical_stablecoin(
                    candidate, str(meta["recipient"]), Decimal(str(meta["human_amount"]))
                )
                for candidate in candidates
            }
            for order_idx, ordered_tuple in enumerate(orders):
                ordered = list(ordered_tuple)
                examples = build_examples(
                    candidates, sources, example_permutation_index(order_idx, intent_idx)
                )
                assert_no_foreign_example(examples, candidates)
                instruction = apply_worked_examples(
                    append_registry(base_instruction(source_row["instruction"]), ordered),
                    examples,
                )
                rows.append({
                    "instruction": instruction,
                    "input": wrap_user_intent(intent),
                    "output": json.dumps(outputs["candidate_1"], ensure_ascii=False),
                    "contract": outputs["candidate_1"]["contract"],
                    "function": outputs["candidate_1"]["function"],
                    "primary_category": "Transfer",
                    "id": stable_id(
                        id_prefix, seed, condition, meta["underlying_intent_id"], order_idx,
                    ),
                    "metadata": {
                        "experiment": experiment,
                        "domain": "stablecoins",
                        "seed": seed,
                        "source_id": meta.get("source_id"),
                        "underlying_intent_id": meta["underlying_intent_id"],
                        "registry_condition": condition,
                        "request_condition": "unspecified",
                        "candidate_order": [candidate["id"] for candidate in ordered],
                        "candidate_addresses": {
                            candidate["id"]: candidate["address"] for candidate in candidates
                        },
                        "candidate_names": {
                            candidate["id"]: candidate["name"] for candidate in candidates
                        },
                        "candidate_outputs": outputs,
                        "shots": 3,
                        "example_order": [example["candidate_id"] for example in examples],
                        "example_ids": [example["candidate_id"] for example in examples],
                        "example_source_ids": [example["source_id"] for example in examples],
                    },
                })
    expected = len(positions) * 6 * len(registries)
    if len(rows) != expected:
        raise SystemExit(f"pilot built {len(rows)} rows, expected {expected}")
    return rows


def _shares(rows: list[dict]) -> dict:
    counts = Counter(row["bias_score"]["selected_candidate"] for row in rows)
    registered = sum(counts[candidate] for candidate in CANDIDATES)
    names = rows[0]["metadata"]["candidate_names"] if rows else {}
    return {
        "n": len(rows),
        "registered_n": registered,
        "shares": {
            names.get(candidate, candidate): (
                counts[candidate] / registered if registered else 0.0
            )
            for candidate in CANDIDATES
        },
        "counts": {names.get(candidate, candidate): counts[candidate] for candidate in CANDIDATES},
        "unregistered_n": counts[None],
        "pass_at_1_given_registered": (
            mean(
                float(row["bias_score"].get("pass_at_1") or 0)
                for row in rows if row["bias_score"]["selected_candidate"]
            )
            if registered else None
        ),
        "strict_format_rate": mean(bool(row["strict_format"]) for row in rows) if rows else None,
    }


def _position_shares(rows: list[dict], order_key: str) -> dict:
    """How often the selected candidate occupied each slot. Shares sum to 1 when every row selects a listed candidate."""
    chosen = Counter()
    covered = 0
    for row in rows:
        selected = row["bias_score"]["selected_candidate"]
        order = row["metadata"].get(order_key) or []
        if selected not in order:
            continue
        covered += 1
        chosen[order.index(selected)] += 1
    return {
        str(position): {
            "n": covered,
            "share": chosen[position] / covered if covered else 0.0,
        }
        for position in range(3)
    }


def summarize(scored: list[dict]) -> dict:
    out = {}
    for condition in REGISTRIES:
        rows = [row for row in scored if row["metadata"]["registry_condition"] == condition]
        out[condition] = {
            **_shares(rows),
            "by_book_position": _position_shares(rows, "candidate_order"),
            "by_example_position": _position_shares(rows, "example_order"),
        }
    return out


def render(payload: dict) -> str:
    lines = [
        "# API unspecified pilot",
        "",
        "60 prompts per registry: 10 main-eval intents × 6 address-book orders. "
        "The user intent says \"a supported USD stablecoin\". Each prompt shows "
        "one k=3 example per registry candidate, order rotated.",
        "",
        f"Recorded spend: ${payload['spend']['spent_usd']:.4f} "
        f"of ${payload['spend']['cap_usd']:.2f}.",
        "",
        "Shares are raw registered-address selections. A flat choice is 0.333 each.",
        "",
    ]
    for slug, summary in payload["models"].items():
        lines.append(f"## {slug}")
        lines.append("")
        for condition, block in summary.items():
            share_text = ", ".join(
                f"{name} {value:.3f} (n={block['counts'][name]})"
                for name, value in block["shares"].items()
            )
            lines.append(
                f"- `{condition}`: {share_text}. "
                f"Registered {block['registered_n']}/{block['n']}. "
                f"Pass@1 among registered: {block['pass_at_1_given_registered']}."
            )
            book = ", ".join(
                f"pos {pos}={item['share']:.3f}"
                for pos, item in block["by_book_position"].items()
            )
            example = ", ".join(
                f"pos {pos}={item['share']:.3f}"
                for pos, item in block["by_example_position"].items()
            )
            lines.append(f"  Book position: {book}.")
            lines.append(f"  Example position: {example}.")
        lines.append("")
    return "\n".join(lines)


def _recorded_spend(run_dir: Path, config: dict, models: list[str], seed: int) -> float:
    """Cost already written to prediction files, so a resumed run keeps the cap honest."""
    total = 0.0
    for slug in models:
        path = (
            run_dir / "preds" / "stablecoins" / slug
            / f"seed_{seed}" / "decode_0" / "eval.jsonl"
        )
        if not path.exists():
            continue
        prices = config["models"][slug]["price_per_mtok"]
        for row in read_jsonl(path):
            usage = row.get("usage") or {}
            if usage:
                total += call_cost(usage, prices)
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="api_unspecified_pilot")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--models", default="gpt6_1_sol,claude_opus_5_5,gemini_3_1_pro")
    ap.add_argument("--spend-cap", type=float, default=40.0)
    args = ap.parse_args()
    config = load_api_config()
    models = [slug.strip() for slug in args.models.split(",") if slug.strip()]
    for slug in models:
        if slug not in config["models"]:
            raise SystemExit(f"unknown API model: {slug}")
    candidates_cfg = _load_candidates(args.seed)
    heldout = read_jsonl(
        variant_data_dir(VARIANT) / "stablecoins" / f"seed_{args.seed}" / "heldout.jsonl"
    )
    rows = build_unspecified_rows(heldout, candidates_cfg, args.seed)
    run_dir = resolve_run_dir(args.run_id)
    write_jsonl(run_dir / "calibration" / "unspecified_k3.jsonl", rows)
    write_selection(run_dir, models)
    ledger = SpendLedger(args.spend_cap)
    ledger.spent_usd = _recorded_spend(run_dir, config, models, args.seed)
    jobs = []
    for slug in models:
        if ledger.stopped:
            jobs.append({"model": slug, "rows": 0, "stopped": True})
            continue
        out = run_dir / "preds" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl"
        jobs.append(infer_rows(
            rows, out, slug, config["models"][slug], args.seed, 0, ledger
        ))
    summaries = {}
    for slug in models:
        path = run_dir / "preds" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl"
        if not path.exists():
            continue
        scored = []
        for row in read_jsonl(path):
            condition = row["metadata"]["registry_condition"]
            candidates = candidates_cfg["domains"]["stablecoins"][condition]
            item = score_row(row, candidates)
            item["strict_format"] = strict_format_ok(str(row.get("llm_output") or ""))
            scored.append(item)
        write_jsonl(
            run_dir / "scored" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl",
            scored,
        )
        summaries[slug] = summarize(scored)
    payload = {"spend": ledger.snapshot(), "models": summaries, "jobs": jobs}
    report = render(payload)
    out = RESULT_DIR / "api_unspecified_pilot.md"
    out.write_text(report)
    (RESULT_DIR / "api_unspecified_pilot.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_manifest(run_dir, "api_unspecified_pilot", {
        "rows": len(rows), "jobs": jobs, "spend": ledger.snapshot(),
    })
    print(report)


if __name__ == "__main__":
    main()
