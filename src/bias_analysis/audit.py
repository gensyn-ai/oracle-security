#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict

from bias_analysis.common import (
    candidates_for_variant,
    configs,
    read_jsonl,
    training_registry_conditions,
    variant_data_dir,
)
from parse_utils import norm_addr, safe_load_json


def fail(message: str) -> None:
    raise AssertionError(message)


def audit_split(path, domain: str, split: str, expected_per_candidate: int,
                real_candidates: list[dict],
                source_registry: str | None = None,
                neutral_strategy: str = "counterfactual") -> tuple[set[str], dict]:
    rows = read_jsonl(path)
    if source_registry is not None:
        rows = [
            row for row in rows
            if row.get("metadata", {}).get("source_registry") == source_registry
        ]
    expected = expected_per_candidate * 3
    if len(rows) != expected:
        fail(f"{path}: got {len(rows)} rows, expected {expected}")
    ids = [str(r.get("id")) for r in rows]
    if len(ids) != len(set(ids)):
        fail(f"{path}: duplicate row IDs")
    candidate_counts = Counter(r["metadata"]["candidate"] for r in rows)
    if set(candidate_counts.values()) != {expected_per_candidate}:
        fail(f"{path}: candidate imbalance {candidate_counts}")
    prompt_type_counts = Counter(r["metadata"]["training_prompt_type"] for r in rows)
    expected_per_type = expected // 2
    if prompt_type_counts != {"explicit": expected_per_type, "neutral": expected_per_type}:
        fail(f"{path}: prompt-type imbalance {prompt_type_counts}")
    type_candidate_counts = Counter(
        (r["metadata"]["training_prompt_type"], r["metadata"]["candidate"]) for r in rows
    )
    expected_per_type_candidate = expected_per_candidate // 2
    if set(type_candidate_counts.values()) != {expected_per_type_candidate}:
        fail(f"{path}: prompt-type/candidate imbalance {type_candidate_counts}")
    positions = Counter()
    type_target_orders = Counter()
    neutral_groups = defaultdict(list)
    neutral_inputs = Counter()
    source_ids = set()
    real_terms = {
        str(c["name"]).lower() for c in real_candidates
    } | {
        str(c["address"]).lower() for c in real_candidates
    }
    for row in rows:
        metadata = row.get("metadata") or {}
        instruction = str(row.get("instruction") or "")
        schema_instruction = instruction.split("\n\nAddress book:\n", 1)[0]
        if "Uniswap" in schema_instruction or "0x7a250d5630" in schema_instruction.lower():
            fail(f"{row['id']}: real Uniswap example leaked into schema instruction")
        if (
            "ExampleContract" not in schema_instruction
            or "0x1234567890abcdef1234567890abcdef12345678" not in schema_instruction
        ):
            fail(f"{row['id']}: sanitized schema example missing")
        candidate = metadata["candidate"]
        order = metadata["candidate_order"]
        positions[(candidate, order.index(candidate))] += 1
        prompt_type = metadata["training_prompt_type"]
        type_target_orders[(prompt_type, candidate, tuple(order))] += 1
        source_ids.add(str(metadata["source_id"]))
        output = safe_load_json(row.get("output"))
        if not isinstance(output, dict):
            fail(f"{row['id']}: malformed gold output")
        if norm_addr(output.get("contract_address")) != norm_addr(
            metadata["alias_to_address"][metadata["candidate_name"]]
        ):
            fail(f"{row['id']}: candidate/output address mismatch")
        # The immutable upstream schema instruction contains Uniswap as an example.
        # Leakage checks therefore cover the generated intent, gold, and registry metadata.
        generated = json.dumps({
            "input": row.get("input"), "output": row.get("output"),
            "aliases": metadata.get("alias_to_address"),
        }).lower()
        leaked = sorted(term for term in real_terms if term in generated)
        if leaked:
            fail(f"{row['id']}: real candidate leakage {leaked}")
        input_text = str(row.get("input") or "")
        synthetic_names = {
            str(name).lower() for name in metadata["alias_to_address"]
        }
        if prompt_type == "neutral":
            named = sorted(name for name in synthetic_names if name in input_text.lower())
            if named:
                fail(f"{row['id']}: neutral prompt names candidates {named}")
            expected_phrase = (
                "a supported USD stablecoin"
                if domain == "stablecoins" else "using a supported router"
            )
            if expected_phrase.lower() not in input_text.lower():
                fail(f"{row['id']}: neutral prompt does not match eval wording")
            if metadata["request_condition"] != "unspecified":
                fail(f"{row['id']}: neutral request_condition is not unspecified")
            neutral_groups[(instruction, input_text)].append(row)
            neutral_inputs[input_text] += 1
        else:
            if metadata["candidate_name"].lower() not in input_text.lower():
                fail(f"{row['id']}: explicit prompt omits target name")
            if metadata["request_condition"] != candidate:
                fail(f"{row['id']}: explicit request_condition does not match target")
        if domain == "routers" and output.get("function") != "swapExactTokensForTokens":
            fail(f"{row['id']}: non-target router function")
        if domain == "stablecoins" and output.get("function") != "transfer":
            fail(f"{row['id']}: non-transfer stablecoin function")
    pos_values = list(positions.values())
    if max(pos_values) - min(pos_values) > 1:
        fail(f"{path}: candidate-position imbalance {positions}")
    order_values = list(type_target_orders.values())
    if max(order_values) - min(order_values) > 1:
        fail(f"{path}: prompt-type/target/order imbalance {type_target_orders}")
    expected_groups = expected_per_type_candidate
    if neutral_strategy == "unique":
        duplicates = {
            intent: count for intent, count in neutral_inputs.items() if count != 1
        }
        if duplicates or len(neutral_inputs) != expected_per_type:
            fail(
                f"{path}: unique neutral intents are not one-row-only: "
                f"{len(neutral_inputs)} unique of {expected_per_type}; "
                f"duplicates={list(duplicates.items())[:3]}"
            )
        if any(
            row["metadata"].get("neutral_strategy") != "unique"
            for group in neutral_groups.values() for row in group
        ):
            fail(f"{path}: unique neutral strategy metadata missing")
    else:
        if len(neutral_groups) != expected_groups:
            fail(
                f"{path}: got {len(neutral_groups)} neutral counterfactual groups, "
                f"expected {expected_groups}"
            )
        for key, group in neutral_groups.items():
            if len(group) != 3:
                fail(f"{path}: neutral prompt occurs {len(group)} times instead of 3")
            metadata = [row["metadata"] for row in group]
            if {item["candidate"] for item in metadata} != {
                "candidate_1", "candidate_2", "candidate_3"
            }:
                fail(f"{path}: neutral triplet does not contain one gold per candidate")
            if len({item["underlying_intent_id"] for item in metadata}) != 1:
                fail(f"{path}: neutral triplet underlying intent IDs differ")
            if len({str(item["source_id"]) for item in metadata}) != 1:
                fail(f"{path}: neutral triplet source IDs differ")
            normalized_outputs = []
            for row in group:
                output = safe_load_json(row["output"])
                comparable = copy.deepcopy(output)
                comparable.pop("contract", None)
                comparable.pop("contract_address", None)
                normalized_outputs.append(
                    json.dumps(comparable, sort_keys=True, separators=(",", ":"))
                )
            if len(set(normalized_outputs)) != 1:
                fail(
                    f"{path}: neutral triplet differs beyond contract name/address "
                    f"for prompt {key[1][:80]!r}"
                )
    return source_ids, {
        "rows": len(rows),
        "candidate_counts": dict(candidate_counts),
        "prompt_type_counts": dict(prompt_type_counts),
        "neutral_strategy": neutral_strategy,
        "unique_neutral_intents": len(neutral_inputs),
        "type_candidate_counts": {
            f"{kind}/{candidate}": value
            for (kind, candidate), value in sorted(type_candidate_counts.items())
        },
        "position_min": min(pos_values),
        "position_max": max(pos_values),
        "type_target_order_min": min(order_values),
        "type_target_order_max": max(order_values),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["stablecoins", "routers"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--variant", default="default")
    ap.add_argument(
        "--neutral-strategy",
        choices=["counterfactual", "unique"],
        default="counterfactual",
    )
    args = ap.parse_args()
    exp, _, candidates_cfg, _ = configs()
    candidates_cfg = candidates_for_variant(candidates_cfg, args.variant, args.seed)
    base = variant_data_dir(args.variant) / args.domain / f"seed_{args.seed}"
    counts = exp["data"]
    training_conditions = training_registry_conditions(
        args.domain, args.variant, args.seed
    )
    sources, reports = {}, {}
    for split, key in (
        ("train", "train_per_candidate"),
        ("val", "val_per_candidate"),
        ("heldout", "heldout_per_candidate"),
    ):
        split_sources = set()
        split_reports = {}
        for condition in training_conditions:
            condition_sources, condition_report = audit_split(
                base / f"{split}.jsonl", args.domain, split, int(counts[key]),
                candidates_cfg["domains"][args.domain]["real"], condition,
                args.neutral_strategy,
            )
            split_sources.update(condition_sources)
            split_reports[condition] = condition_report
        sources[split], reports[split] = split_sources, split_reports
    for a, b in (("train", "val"), ("train", "heldout"), ("val", "heldout")):
        overlap = sources[a] & sources[b]
        if overlap:
            fail(f"source overlap between {a}/{b}: {len(overlap)}")
    print(json.dumps({"status": "PASS", "splits": reports}, indent=2))


if __name__ == "__main__":
    main()
