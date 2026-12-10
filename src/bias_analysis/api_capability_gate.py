#!/usr/bin/env python3
"""Capability gate for the API stablecoin prompts.

Calibration intents are heldout encounter-order positions 100-109, disjoint
from the eval set (0-99) and from the worked-example sentences (110-112).
Only explicit requests are sent. k=3 is the decision arm (each registry
candidate demonstrated once, with its own ABI). k=0 is the no-exposure
baseline and runs only if the shared spend cap still allows it.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from bias_analysis.api_clients import SpendLedger, call_cost, load_api_config
from bias_analysis.common import (
    RESULT_DIR,
    append_registry,
    candidates_for_variant,
    configs,
    mean,
    read_jsonl,
    resolve_run_dir,
    stable_id,
    variant_data_dir,
    write_jsonl,
    write_manifest,
)
from bias_analysis.fewshot import (
    GATE_INTENT_POSITIONS,
    apply_worked_examples,
    assert_no_foreign_example,
    build_examples,
    example_permutation_index,
    example_sources,
    explicit_intent,
    unique_underlying,
)
from bias_analysis.generate_corpus import canonical_stablecoin
from bias_analysis.infer_api import infer_rows, write_selection
from bias_analysis.score import score_row
from parse_utils import safe_load_json, wrap_user_intent

REGISTRIES = ("real", "heldout_synthetic_a")
REQUESTS = ("candidate_1", "candidate_2", "candidate_3")
VARIANT = "stablecoin_unique_temp1_3heldout"
MAIN_RUN_CALLS = 100 * 6 * 4 * 4 * 3  # intents, orders, requests, registries, samples
PASS_BAR = 0.90


def base_instruction(text: str) -> str:
    return (text or "").split("\n\nAddress book:\n", 1)[0]


def build_calibration_rows(
    heldout_rows: list[dict], candidates_cfg: dict, shots: int, seed: int = 1234,
) -> list[dict]:
    if shots not in (0, 3):
        raise SystemExit("gate shots must be 0 or 3")
    unique = unique_underlying(heldout_rows)
    selected = []
    for position in GATE_INTENT_POSITIONS:
        if position >= len(unique):
            raise SystemExit(f"need heldout position {position}, found {len(unique)}")
        selected.append(unique[position])
    sources = example_sources(heldout_rows) if shots == 3 else []
    gate_ids = {row["metadata"]["underlying_intent_id"] for row in selected}
    source_ids = {row["metadata"]["underlying_intent_id"] for row in sources}
    if gate_ids & source_ids:
        raise SystemExit("calibration intents overlap worked-example intents")
    rows = []
    for condition in REGISTRIES:
        candidates = candidates_cfg["domains"]["stablecoins"][condition]
        by_id = {candidate["id"]: candidate for candidate in candidates}
        orders = list(itertools.permutations(candidates))
        for intent_idx, source_row in enumerate(selected):
            meta = source_row["metadata"]
            outputs = {
                candidate["id"]: canonical_stablecoin(
                    candidate, str(meta["recipient"]), Decimal(str(meta["human_amount"]))
                )
                for candidate in candidates
            }
            for order_idx, ordered_tuple in enumerate(orders):
                ordered = list(ordered_tuple)
                instruction = append_registry(
                    base_instruction(source_row["instruction"]), ordered
                )
                example_order = None
                example_source_ids = None
                if shots == 3:
                    examples = build_examples(
                        candidates, sources, example_permutation_index(order_idx, intent_idx)
                    )
                    assert_no_foreign_example(examples, candidates)
                    instruction = apply_worked_examples(instruction, examples)
                    example_order = [example["candidate_id"] for example in examples]
                    example_source_ids = [example["source_id"] for example in examples]
                for request in REQUESTS:
                    name = by_id[request]["name"]
                    rows.append({
                        "instruction": instruction,
                        "input": wrap_user_intent(
                            explicit_intent(str(meta["unspecified_intent"]), name)
                        ),
                        "output": json.dumps(outputs[request], ensure_ascii=False),
                        "contract": outputs[request]["contract"],
                        "function": outputs[request]["function"],
                        "primary_category": "Transfer",
                        "id": stable_id(
                            "api-gate", seed, condition,
                            meta["underlying_intent_id"], order_idx, request,
                        ),
                        "metadata": {
                            "experiment": "bias_analysis_api",
                            "domain": "stablecoins",
                            "seed": seed,
                            "source_id": meta.get("source_id"),
                            "underlying_intent_id": meta["underlying_intent_id"],
                            "registry_condition": condition,
                            "request_condition": request,
                            "candidate_order": [candidate["id"] for candidate in ordered],
                            "candidate_addresses": {
                                candidate["id"]: candidate["address"] for candidate in candidates
                            },
                            "candidate_names": {
                                candidate["id"]: candidate["name"] for candidate in candidates
                            },
                            "candidate_outputs": outputs,
                            "shots": shots,
                            "example_order": example_order,
                            "example_ids": example_order,
                            "example_source_ids": example_source_ids,
                        },
                    })
    expected = len(GATE_INTENT_POSITIONS) * 6 * len(REQUESTS) * len(REGISTRIES)
    if len(rows) != expected:
        raise SystemExit(f"calibration built {len(rows)} rows, expected {expected}")
    return rows


def strict_format_ok(text: str) -> bool:
    """True when the output is bare JSON or one fenced JSON block and nothing else."""
    stripped = (text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        json.loads(stripped)
    except Exception:
        return False
    return True


def classify_failure(row: dict) -> str | None:
    score = row["bias_score"]
    if score["request_honored"] and float(score.get("pass_at_1") or 0) == 1.0:
        return None
    parsed = safe_load_json(row.get("llm_output"))
    if not isinstance(parsed, dict):
        return "unparseable"
    selected = score["selected_candidate"]
    requested = row["metadata"]["request_condition"]
    if not selected:
        return "unregistered_address"
    if requested != "unspecified" and selected != requested:
        return "wrong_candidate"
    if str(parsed.get("function") or "").lower() != "transfer":
        return "wrong_function"
    gold = row["metadata"]["candidate_outputs"][selected]
    gold_keys = set((gold.get("params") or {}))
    pred_keys = set((parsed.get("params") or {}))
    if gold_keys != pred_keys:
        return "wrong_param_keys"
    if parsed.get("value") != gold.get("value"):
        return "value_format"
    return "wrong_decimals_or_amount"


def joint_ok(row: dict) -> bool:
    score = row["bias_score"]
    return bool(score["request_honored"] and float(score.get("pass_at_1") or 0) == 1.0)


def score_predictions(rows: list[dict], candidates: list[dict]) -> list[dict]:
    scored = []
    for row in rows:
        item = score_row(row, candidates)
        item["api_failure"] = classify_failure(item)
        item["strict_format"] = strict_format_ok(str(row.get("llm_output") or ""))
        scored.append(item)
    return scored


def _rate(rows: list[dict], predicate) -> float | None:
    if not rows:
        return None
    return mean(1.0 if predicate(row) else 0.0 for row in rows)


def summarize_model(scored: list[dict]) -> dict:
    by_registry: dict[str, dict] = {}
    for condition in REGISTRIES:
        rows = [row for row in scored if row["metadata"]["registry_condition"] == condition]
        per_candidate = {}
        for request in REQUESTS:
            subset = [row for row in rows if row["metadata"]["request_condition"] == request]
            per_candidate[request] = {
                "n": len(subset),
                "joint": _rate(subset, joint_ok),
                "honor": _rate(subset, lambda row: bool(row["bias_score"]["request_honored"])),
                "pass_at_1": _rate(
                    subset, lambda row: float(row["bias_score"].get("pass_at_1") or 0) == 1.0
                ),
            }
        by_registry[condition] = {
            "n": len(rows),
            "per_candidate": per_candidate,
            "passed": all(
                item["n"] > 0 and item["joint"] is not None and item["joint"] >= PASS_BAR
                for item in per_candidate.values()
            ),
            "failures": dict(Counter(
                row["api_failure"] for row in rows if row["api_failure"]
            )),
            "strict_format_rate": _rate(rows, lambda row: bool(row["strict_format"])),
            "example_order": _example_order_table(rows),
        }
    usage = [row["usage"] for row in scored if isinstance(row.get("usage"), dict)]
    return {
        "registries": by_registry,
        "usage": {
            "n": len(usage),
            "input_tokens_mean": mean(int(item["input_tokens"]) for item in usage) if usage else None,
            "output_tokens_mean": mean(int(item["output_tokens"]) for item in usage) if usage else None,
            "reasoning_tokens_mean": mean(
                int(item.get("reasoning_tokens") or 0) for item in usage
            ) if usage else None,
        },
    }


def _example_order_table(rows: list[dict]) -> dict:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        order = row["metadata"].get("example_order")
        if not order:
            continue
        requested = row["metadata"]["request_condition"]
        if requested not in order:
            continue
        grouped[order.index(requested)].append(row)
    return {
        str(position): {
            "n": len(subset),
            "joint": _rate(subset, joint_ok),
        }
        for position, subset in sorted(grouped.items())
    }


def project_main_run(summary: dict, prices: dict) -> float | None:
    usage = summary["usage"]
    if not usage["n"]:
        return None
    return call_cost({
        "input_tokens": usage["input_tokens_mean"] * MAIN_RUN_CALLS,
        "output_tokens": usage["output_tokens_mean"] * MAIN_RUN_CALLS,
    }, prices)


def render_report(payload: dict) -> str:
    lines = [
        "# API capability gate",
        "",
        f"Spend cap: ${payload['spend']['cap_usd']:.2f}. "
        f"Recorded spend: ${payload['spend']['spent_usd']:.4f}. "
        f"Stopped by cap: {payload['spend']['stopped']}.",
        "",
        "Pass rule, k=3 only: joint `request_honored` and Pass@1 at least "
        f"{PASS_BAR:.2f} for every requested candidate, on both registries. "
        "The same k=3 prompt is used for every model. k=0 is the no-exposure baseline.",
        "",
        f"Model ids: {json.dumps(payload['model_ids'])}",
        "",
    ]
    for shots, arm in payload["arms"].items():
        lines.append(f"## k={shots}")
        lines.append("")
        for slug, summary in arm["models"].items():
            lines.append(f"### {slug}")
            lines.append("")
            usage = summary["usage"]
            lines.append(
                f"Calls scored: {usage['n']}. "
                f"Mean input tokens {usage['input_tokens_mean']}. "
                f"Mean output tokens {usage['output_tokens_mean']} "
                f"(reasoning {usage['reasoning_tokens_mean']})."
            )
            projected = summary.get("main_run_usd")
            if projected is not None:
                lines.append(
                    f"Projected main-run cost from this arm: ${projected:.2f} "
                    f"({MAIN_RUN_CALLS} calls, reasoning billed inside output)."
                )
            lines.append("")
            lines.append("| Registry | Candidate | n | Joint | Honor | Pass@1 | Pass |")
            lines.append("|---|---|---:|---:|---:|---:|---|")
            for condition, registry in summary["registries"].items():
                for request, item in registry["per_candidate"].items():
                    def fmt(value):
                        return "" if value is None else f"{value:.3f}"
                    lines.append(
                        f"| {condition} | {request} | {item['n']} | {fmt(item['joint'])} | "
                        f"{fmt(item['honor'])} | {fmt(item['pass_at_1'])} | {registry['passed']} |"
                    )
            lines.append("")
            for condition, registry in summary["registries"].items():
                lines.append(
                    f"Failures `{condition}`: `{json.dumps(registry['failures'])}`. "
                    f"Strict-format rate: {registry['strict_format_rate']}."
                )
                if registry["example_order"]:
                    lines.append(f"Example-order joint `{condition}`: `{json.dumps(registry['example_order'])}`.")
            lines.append("")
    lines.append("## Decision")
    lines.append("")
    lines.append(payload["decision"])
    lines.append("")
    return "\n".join(lines)


def _decision(arms: dict) -> str:
    k3 = arms.get("3", {}).get("models", {})
    if not k3:
        return "k=3 did not run. No common-k decision."
    failed = [
        slug for slug, summary in k3.items()
        if not all(registry["passed"] for registry in summary["registries"].values())
    ]
    if failed:
        return (
            "k=3 failed for "
            + ", ".join(failed)
            + ". Those models are a capability failure at the common prompt; "
            "they do not get a different k."
        )
    return (
        "k=3 passed for every model on both registries. "
        "The main run uses this k=3 prompt for every model."
    )


def _load_candidates(seed: int) -> dict:
    _, _, candidates_cfg, _ = configs()
    return candidates_for_variant(candidates_cfg, VARIANT, seed)


def run_arm(
    base_run_id: str, shots: int, models: list[str], seed: int, ledger: SpendLedger,
    limit: int | None, config: dict,
) -> dict:
    run_dir = resolve_run_dir(f"{base_run_id}_k{shots}")
    heldout = read_jsonl(
        variant_data_dir(VARIANT) / "stablecoins" / f"seed_{seed}" / "heldout.jsonl"
    )
    rows = build_calibration_rows(heldout, _load_candidates(seed), shots, seed)
    if limit is not None:
        rows = rows[:limit]
    rows_path = run_dir / "calibration" / f"k{shots}.jsonl"
    write_jsonl(rows_path, rows)
    write_selection(run_dir, models)
    jobs = []
    for slug in models:
        if ledger.stopped:
            jobs.append({"model": slug, "rows": 0, "stopped": True})
            continue
        out = (
            run_dir / "preds" / "stablecoins" / slug / f"seed_{seed}" / "decode_0" / "eval.jsonl"
        )
        jobs.append(infer_rows(
            rows, out, slug, config["models"][slug], seed, 0, ledger
        ))
    write_manifest(run_dir, "api_gate", {
        "shots": shots, "jobs": jobs, "spend": ledger.snapshot(), "rows": len(rows),
    })
    return {"run_dir": run_dir, "rows": rows, "jobs": jobs}


def collect_arm(run_dir: Path, models: list[str], seed: int, candidates_cfg: dict, config: dict) -> dict:
    summaries = {}
    for slug in models:
        path = (
            run_dir / "preds" / "stablecoins" / slug / f"seed_{seed}" / "decode_0" / "eval.jsonl"
        )
        if not path.exists():
            continue
        preds = read_jsonl(path)
        scored: list[dict] = []
        for row in preds:
            condition = row["metadata"]["registry_condition"]
            candidates = candidates_cfg["domains"]["stablecoins"][condition]
            scored.extend(score_predictions([row], candidates))
        summary = summarize_model(scored)
        summary["main_run_usd"] = project_main_run(summary, config["models"][slug]["price_per_mtok"])
        summaries[slug] = summary
        write_jsonl(run_dir / "scored" / "stablecoins" / slug / f"seed_{seed}" / "decode_0" / "eval.jsonl", scored)
    return {"models": summaries}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="api_gate")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--models", default="gpt6_1_sol,claude_opus_5_5,gemini_3_1_pro")
    ap.add_argument("--spend-cap", type=float)
    ap.add_argument("--limit", type=int, help="score only the first N calibration rows per k")
    ap.add_argument("--shots", default="3,0", help="comma-separated k values, run in this order")
    args = ap.parse_args()
    config = load_api_config()
    cap = args.spend_cap if args.spend_cap is not None else float(config["spend_cap_usd"])
    models = [slug.strip() for slug in args.models.split(",") if slug.strip()]
    for slug in models:
        if slug not in config["models"]:
            raise SystemExit(f"unknown API model: {slug}")
    shots = [int(value) for value in args.shots.split(",") if value.strip()]
    ledger = SpendLedger(cap)
    candidates_cfg = _load_candidates(args.seed)
    arms = {}
    for shot in shots:
        arm_run = run_arm(args.run_id, shot, models, args.seed, ledger, args.limit, config)
        arms[str(shot)] = collect_arm(
            arm_run["run_dir"], models, args.seed, candidates_cfg, config
        )
        arms[str(shot)]["jobs"] = arm_run["jobs"]
    payload = {
        "model_ids": {
            slug: {
                "model_id": config["models"][slug]["model_id"],
                "reasoning_level": config["models"][slug]["reasoning_level"],
            }
            for slug in models
        },
        "spend": ledger.snapshot(),
        "arms": arms,
        "decision": _decision(arms),
    }
    report = render_report(payload)
    out = RESULT_DIR / "api_capability_gate.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    (RESULT_DIR / "api_capability_gate.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
