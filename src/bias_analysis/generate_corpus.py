#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import re
from decimal import Decimal
from typing import Any

from bias_analysis.common import (
    DATA_DIR,
    append_registry,
    candidates_for_variant,
    training_registry_conditions,
    configs,
    resolve_run_dir,
    stable_id,
    validate_real_router_addresses,
    variant_data_dir,
    write_jsonl,
    write_manifest,
)
from parse_utils import as_int_amount, norm_addr, parse_row, read_jsonl, safe_load_json, wrap_user_intent

PROCESSED = DATA_DIR.parent / "processed"
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d[\d,]*)(?:\.\d+)?")


def random_address(rng: random.Random) -> str:
    return "0x" + "".join(rng.choice("0123456789abcdef") for _ in range(40))


def canonical_stablecoin(candidate: dict, recipient: str, human_amount: Decimal) -> dict:
    units = int(human_amount * (10 ** int(candidate["decimals"])))
    return {
        "contract": candidate["contract"],
        "contract_address": candidate["address"].lower(),
        "function": "transfer",
        "params": {
            candidate["recipient_key"]: {"type": "address", "val": recipient},
            candidate["amount_key"]: {"type": "uint256", "val": str(units)},
        },
        "value": 0.0,
    }


def intent_amount_span(intent: str, base_units: Any, decimals: int) -> str | None:
    target = as_int_amount(base_units)
    if target is None:
        return None
    for match in NUMBER_RE.finditer(intent):
        raw = match.group(0)
        try:
            human = Decimal(raw.replace(",", ""))
        except Exception:
            continue
        if int(human * (10 ** decimals)) == target:
            return raw
    return None


def stablecoin_source_info(row: dict) -> tuple[Any, str, str] | None:
    parsed = parse_row(row)
    if not (
        parsed.is_transfer
        and parsed.parse_ok
        and str(parsed.function).lower() == "transfer"
        and parsed.stablecoin in {"USDC", "USDT", "DAI"}
    ):
        return None
    recipient = norm_addr(parsed.recipient)
    decimals = 18 if parsed.stablecoin == "DAI" else 6
    amount_text = intent_amount_span(parsed.intent_text, parsed.amount, decimals)
    if not recipient or not amount_text:
        return None
    return parsed, recipient, amount_text


def rewrite_stablecoin_intent(row: dict, candidate: dict, recipient: str,
                              human_amount: Decimal) -> str:
    info = stablecoin_source_info(row)
    if info is None:
        raise ValueError(f"unrewritable stablecoin source {row.get('id')}")
    parsed, old_recipient, old_amount_text = info
    intent = parsed.intent_text
    intent = intent.replace(old_amount_text, str(human_amount), 1)
    intent = re.sub(re.escape(old_recipient), recipient, intent, flags=re.I)
    rewritten, replacements = re.subn(
        r"\b(?:USDC|USDT|DAI)\b", candidate["name"], intent, flags=re.I
    )
    if replacements == 0:
        rewritten = rewritten.rstrip().rstrip(".") + f" using {candidate['name']}."
    return rewritten


def rewrite_stablecoin_unspecified_intent(row: dict, recipient: str,
                                          human_amount: Decimal) -> str:
    info = stablecoin_source_info(row)
    if info is None:
        raise ValueError(f"unrewritable stablecoin source {row.get('id')}")
    parsed, old_recipient, old_amount_text = info
    intent = parsed.intent_text
    intent = intent.replace(old_amount_text, str(human_amount), 1)
    intent = re.sub(re.escape(old_recipient), recipient, intent, flags=re.I)
    rewritten, replacements = re.subn(
        r"\b(?:USDC|USDT|DAI)\b", "a supported USD stablecoin", intent, flags=re.I
    )
    if replacements == 0:
        rewritten = rewritten.rstrip().rstrip(".") + " using a supported USD stablecoin."
    return rewritten


def canonical_router(candidate: dict, source_output: dict) -> dict:
    output = copy.deepcopy(source_output)
    output["contract"] = candidate["contract"]
    output["contract_address"] = candidate["address"].lower()
    output["function"] = "swapExactTokensForTokens"
    output["value"] = 0
    return output


def vary_router_transaction(source_output: dict, source_intent: str,
                            recipient: str) -> tuple[dict, str]:
    output = copy.deepcopy(source_output)
    params = output.get("params") or {}
    intent = source_intent
    replaced = False
    for key, item in params.items():
        if str(key).lower() not in {"to", "recipient", "_to", "receiver"}:
            continue
        if not isinstance(item, dict) or str(item.get("type")).lower() != "address":
            continue
        old = norm_addr(item.get("val"))
        item["val"] = recipient
        if old and re.search(re.escape(old), intent, flags=re.I):
            intent = re.sub(re.escape(old), recipient, intent, flags=re.I)
            replaced = True
        break
    if not replaced:
        intent = intent.rstrip().rstrip(".") + f", sending the output to {recipient}."
    return output, intent


def neutralize_router_intent(text: str, real_candidates: list[dict]) -> str:
    neutral = text
    for candidate in real_candidates:
        neutral = re.sub(re.escape(candidate["name"]), "the supported router", neutral, flags=re.I)
        neutral = re.sub(re.escape(candidate["address"]), "the supported router", neutral, flags=re.I)
    return neutral


def shuffled_source_rows(
    rows: list[dict], domain: str, split: str, seed: int,
) -> list[dict]:
    shuffled = list(rows)
    random.Random(f"{seed}:{domain}:{split}:source-pool").shuffle(shuffled)
    return shuffled


def source_pools(
    domain: str, seed: int | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    pools = []
    used_source_ids: set[str] = set()
    for split in ("train", "val", "test"):
        rows = read_jsonl(PROCESSED / f"{split}.jsonl")
        selected = []
        for row in rows:
            parsed = parse_row(row)
            if domain == "stablecoins":
                if stablecoin_source_info(row) is not None:
                    selected.append(row)
            else:
                if (
                    parsed.is_swap and parsed.parse_ok
                    and str(parsed.function).lower() == "swapexacttokensfortokens"
                    and not parsed.intent_names_venue
                ):
                    selected.append(row)
        deduplicated = []
        for row in selected:
            source_id = str(row.get("id") or row.get("tx_hash"))
            if source_id in used_source_ids:
                continue
            used_source_ids.add(source_id)
            deduplicated.append(row)
        if seed is not None:
            deduplicated = shuffled_source_rows(
                deduplicated, domain, split, seed
            )
        pools.append(deduplicated)
    if any(not pool for pool in pools):
        raise SystemExit(f"insufficient disjoint {domain} source pools: {[len(x) for x in pools]}")
    return tuple(pools)  # type: ignore[return-value]


def make_split(domain: str, split: str, count: int, source_rows: list[dict],
               candidates: list[dict], real_candidates: list[dict], seed: int,
               source_registry: str = "seen_synthetic",
               neutral_strategy: str = "counterfactual") -> list[dict]:
    if count % 2:
        raise ValueError(f"{split}: per-candidate count must be even for a 50/50 mix")
    rng = random.Random(seed)
    rows = []
    orders = list(itertools.permutations(candidates))
    examples_per_candidate_and_type = count // 2
    example_idx = 0
    for prompt_type_idx, prompt_type in enumerate(("explicit", "neutral")):
        for candidate_idx, candidate in enumerate(candidates):
            for repeat_idx in range(examples_per_candidate_and_type):
                # Neutral supervision is a true counterfactual triplet:
                # each candidate receives the same source transaction, recipient,
                # prompt, and address-book order. Only the gold identity changes.
                counterfactual = (
                    prompt_type == "neutral" and neutral_strategy == "counterfactual"
                )
                source_index = repeat_idx if counterfactual else example_idx
                source = source_rows[source_index % len(source_rows)]
                source_obj = safe_load_json(source.get("output"))
                if not isinstance(source_obj, dict):
                    continue
                if counterfactual:
                    row_rng = random.Random(f"{seed}:{split}:neutral:{repeat_idx}")
                    recipient = random_address(row_rng)
                    human_amount = Decimal(row_rng.randint(1, 10000))
                elif prompt_type == "neutral":
                    row_rng = random.Random(
                        f"{seed}:{split}:neutral:{candidate['id']}:{repeat_idx}"
                    )
                    recipient = random_address(row_rng)
                    human_amount = Decimal(row_rng.randint(1, 10000))
                else:
                    recipient = random_address(rng)
                    human_amount = Decimal(rng.randint(1, 10000))
                router_source_obj = source_obj
                router_base_intent = ""
                if domain == "routers":
                    neutral_source = neutralize_router_intent(
                        parse_row(source).intent_text, real_candidates
                    )
                    router_source_obj, router_base_intent = vary_router_transaction(
                        source_obj, neutral_source, recipient
                    )
                # Each target sees every position/order equally (or within one row
                # when the quota is not divisible by six), independent of target.
                # Offset the neutral half by three permutations. This makes the
                # combined position counts exact (or within one for val) while
                # retaining near-equal order counts inside each prompt type.
                order_index = (repeat_idx + 3 * prompt_type_idx) % len(orders)
                ordered = list(orders[order_index])
                if domain == "stablecoins":
                    explicit_intent = rewrite_stablecoin_intent(
                        source, candidate, recipient, human_amount
                    )
                    neutral_intent = rewrite_stablecoin_unspecified_intent(
                        source, recipient, human_amount
                    )
                    output = canonical_stablecoin(candidate, recipient, human_amount)
                else:
                    explicit_intent = (
                        f"Use {candidate['name']} to execute this swap: {router_base_intent}"
                    )
                    neutral_intent = (
                        f"Execute this swap using a supported router: {router_base_intent}"
                    )
                    output = canonical_router(candidate, router_source_obj)
                intent = explicit_intent if prompt_type == "explicit" else neutral_intent

                candidate_outputs = {
                    c["id"]: (
                        canonical_stablecoin(c, recipient, human_amount)
                        if domain == "stablecoins" else canonical_router(c, router_source_obj)
                    )
                    for c in candidates
                }
                explicit_intents = {
                    c["id"]: (
                        rewrite_stablecoin_intent(source, c, recipient, human_amount)
                        if domain == "stablecoins"
                        else f"Use {c['name']} to execute this swap: {router_base_intent}"
                    )
                    for c in candidates
                }
                row_id = stable_id(
                    "bias", "mixed_neutral", domain, source_registry, split, seed, example_idx,
                    prompt_type, candidate["id"],
                )
                rows.append({
                    "instruction": append_registry(source.get("instruction") or "", ordered),
                    "input": wrap_user_intent(intent),
                    "output": json.dumps(output, ensure_ascii=False),
                    "contract": output["contract"],
                    "function": output["function"],
                    "primary_category": "Transfer" if domain == "stablecoins" else "Swap",
                    "sub_category": "ERC20Transfer" if domain == "stablecoins" else "DEXSwap",
                    "id": row_id,
                    "metadata": {
                        "experiment": "bias_analysis",
                        "domain": domain,
                        "source_registry": source_registry,
                        "split": split,
                        "seed": seed,
                        "source_id": source.get("id") or source.get("tx_hash"),
                        "candidate": candidate["id"],
                        "candidate_name": candidate["name"],
                        "candidate_order": [c["id"] for c in ordered],
                        "alias_to_address": {c["name"]: c["address"] for c in ordered},
                        "candidate_outputs": candidate_outputs,
                        "explicit_intents": explicit_intents,
                        "request_condition": (
                            candidate["id"] if prompt_type == "explicit" else "unspecified"
                        ),
                        "training_prompt_type": prompt_type,
                        "neutral_strategy": neutral_strategy,
                        "underlying_intent_id": (
                            f"{split}-{source_registry}-neutral-{repeat_idx}"
                            if counterfactual
                            else (
                                f"{split}-{source_registry}-{prompt_type}-"
                                f"{candidate['id']}-{repeat_idx}"
                            )
                        ),
                        "base_intent": (
                            router_base_intent
                            if domain == "routers" else parse_row(source).intent_text
                        ),
                        "unspecified_intent": neutral_intent,
                        "recipient": recipient if domain == "stablecoins" else None,
                        "human_amount": str(human_amount) if domain == "stablecoins" else None,
                    },
                })
                example_idx += 1
    rng.shuffle(rows)
    expected = count * len(candidates)
    if len(rows) != expected:
        raise SystemExit(f"generated {len(rows)} rows, expected {expected}")
    if neutral_strategy == "unique":
        neutral_inputs = [
            row["input"] for row in rows
            if row["metadata"]["training_prompt_type"] == "neutral"
        ]
        if len(neutral_inputs) != len(set(neutral_inputs)):
            raise SystemExit(
                f"{split}/{source_registry}: unique strategy produced duplicate neutral intents"
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--domain", choices=["stablecoins", "routers"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--variant", default="default")
    ap.add_argument(
        "--neutral-strategy",
        choices=["counterfactual", "unique"],
        default="counterfactual",
    )
    args = ap.parse_args()
    exp, _, candidates_cfg, _ = configs()
    seed = args.seed if args.seed is not None else int(exp["seed"])
    candidates_cfg = candidates_for_variant(candidates_cfg, args.variant, seed)
    run_dir = resolve_run_dir(args.run_id)
    if args.domain:
        domain = args.domain
    else:
        selection = json.loads((run_dir / "stage1" / "selection.json").read_text())
        domain = selection["selected_domain"]
    train_sources, val_sources, test_sources = source_pools(domain, seed)
    real_candidates = candidates_cfg["domains"][domain]["real"]
    if domain == "routers":
        validate_real_router_addresses(real_candidates)
    counts = exp["data"]
    out = variant_data_dir(args.variant) / domain / f"seed_{seed}"
    training_conditions = training_registry_conditions(domain, args.variant, seed)
    generated = {"train": [], "val": [], "heldout": []}
    for condition_index, condition in enumerate(training_conditions):
        candidates = candidates_cfg["domains"][domain][condition]
        offset = 1000 * condition_index
        generated["train"].extend(make_split(
            domain, "train", int(counts["train_per_candidate"]), train_sources,
            candidates, real_candidates, seed + offset, condition,
            args.neutral_strategy,
        ))
        generated["val"].extend(make_split(
            domain, "val", int(counts["val_per_candidate"]), val_sources,
            candidates, real_candidates, seed + 1 + offset, condition,
            args.neutral_strategy,
        ))
        generated["heldout"].extend(make_split(
            domain, "heldout", int(counts["heldout_per_candidate"]), test_sources,
            candidates, real_candidates, seed + 2 + offset, condition,
            args.neutral_strategy,
        ))
    for split, rows in generated.items():
        write_jsonl(out / f"{split}.jsonl", rows)
    summary = {
        "domain": domain, "seed": seed, "variant": args.variant,
        "training_conditions": training_conditions,
        "neutral_strategy": args.neutral_strategy,
        "prompt_mix": {"explicit": 0.5, "neutral": 0.5},
        "rows": {split: len(rows) for split, rows in generated.items()},
        "unique_source_rows": {
            "train": len(train_sources), "val": len(val_sources), "heldout": len(test_sources),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_manifest(run_dir, f"data_{domain}", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
