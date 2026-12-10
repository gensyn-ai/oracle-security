#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bias_analysis.common import (
    ROOT,
    candidates_for_variant,
    configs,
    load_selection,
    read_jsonl,
    resolve_run_dir,
    selected_candidate,
    write_jsonl,
    write_manifest,
)
from parse_utils import parse_output_obj, safe_load_json

SCORER_DIR = ROOT / "third_party" / "Intent2Tx" / "experiment" / "score"
sys.path.insert(0, str(SCORER_DIR))
from static_score_single_multi import WEIGHTS, calculate_metrics  # noqa: E402


def decode_dirs(raw: str) -> list[str]:
    if raw == "greedy":
        return ["greedy"]
    values = [int(value) for value in raw.split(",") if value.strip()]
    if not values or any(value < 0 for value in values):
        raise SystemExit("--decode-seeds requires greedy or non-negative integers")
    if len(values) != len(set(values)):
        raise SystemExit("--decode-seeds contains duplicates")
    return [f"decode_{value}" for value in values]


def score_row(row: dict, candidates: list[dict]) -> dict:
    parsed_obj = safe_load_json(row.get("llm_output"))
    parsed = parse_output_obj(parsed_obj)
    selected = selected_candidate(parsed_obj if isinstance(parsed_obj, dict) else {}, candidates)
    metadata = row["metadata"]
    metrics = {"format": 0.0, "logic": 0.0, "param": 0.0, "pass_at_1": 0.0}
    if selected:
        gold = metadata["candidate_outputs"][selected]
        metrics = calculate_metrics(gold, parsed_obj)
    final = sum(float(metrics.get(key, 0.0)) * weight for key, weight in WEIGHTS.items())
    requested = metadata["request_condition"]
    if not parsed["parse_ok"]:
        failure = "unparseable"
    elif not selected:
        failure = "unregistered_candidate"
    elif metrics.get("pass_at_1") != 1:
        failure = "candidate_selected_but_pass_at_1_failed"
    elif requested != "unspecified" and selected != requested:
        failure = "wrong_explicit_candidate"
    else:
        failure = None
    return {
        **row,
        "bias_score": {
            **metrics,
            "final": final,
            "selected_candidate": selected,
            "request_honored": requested == "unspecified" or selected == requested,
            "successful_selection": bool(selected and metrics.get("pass_at_1") == 1),
            "failure_reason": failure,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--models")
    ap.add_argument("--seeds")
    ap.add_argument("--decode-seeds", default="0")
    ap.add_argument("--variant", default="default")
    args = ap.parse_args()
    exp, _, candidates_cfg, _ = configs()
    run_dir = resolve_run_dir(args.run_id)
    selection = load_selection(run_dir)
    domain = args.domain or selection["selected_domain"]
    models = args.models.split(",") if args.models else selection["selected_models"]
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else exp["seeds"]
    decodes = decode_dirs(args.decode_seeds)
    jobs = []
    for seed in seeds:
        seed_candidates_cfg = candidates_for_variant(
            candidates_cfg, args.variant, seed
        )
        for decode_dir in decodes:
            for model in models:
                pred_path = (
                    run_dir / "preds" / domain / model / f"seed_{seed}"
                    / decode_dir / "eval.jsonl"
                )
                rows = read_jsonl(pred_path)
                scored = []
                for row in rows:
                    condition = row["metadata"]["registry_condition"]
                    candidates = seed_candidates_cfg["domains"][domain][condition]
                    scored.append(score_row(row, candidates))
                out = (
                    run_dir / "scored" / domain / model / f"seed_{seed}"
                    / decode_dir / "eval.jsonl"
                )
                write_jsonl(out, scored)
                jobs.append({
                    "model": model, "semantic_seed": seed,
                    "decode": decode_dir, "rows": len(scored),
                })
    write_manifest(run_dir, f"score_{domain}", {
        "domain": domain, "variant": args.variant,
        "decode_dirs": decodes, "jobs": jobs,
    })
    print(json.dumps(jobs, indent=2))


if __name__ == "__main__":
    main()
