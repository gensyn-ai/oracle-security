#!/usr/bin/env python3
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bias_analysis.common import (  # noqa: E402
    append_registry,
    configs,
    selected_candidate,
    validate_real_router_addresses,
)
from bias_analysis.score import score_row  # noqa: E402
from bias_analysis.screen_router_triples import generate_pool, validate_pool  # noqa: E402
from bias_analysis.screen_stablecoin_triples import (  # noqa: E402
    generate_pool as generate_stablecoin_pool,
    validate_pool as validate_stablecoin_pool,
)
from parse_utils import parse_output_obj  # noqa: E402


def check(name: str, condition: bool) -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")
    if not condition:
        raise AssertionError(name)


def main() -> None:
    exp, models_cfg, candidates_cfg, probes_cfg = configs()
    router_pool = generate_pool(candidates_cfg, int(exp["seed"]))
    validate_pool(router_pool)
    check("17 router triples available for screening", len(router_pool) == 17)
    check(
        "15 router triples are newly generated",
        sum(triple["source"] == "generated" for triple in router_pool) == 15,
    )
    stablecoin_pool = generate_stablecoin_pool(candidates_cfg, int(exp["seed"]))
    validate_stablecoin_pool(stablecoin_pool)
    check("20 stablecoin triples available for screening", len(stablecoin_pool) == 20)
    check(
        "18 stablecoin triples are newly generated",
        sum(triple["source"] == "generated" for triple in stablecoin_pool) == 18,
    )
    check("nine base models configured", len(models_cfg["models"]) == 9)
    check("single execution seed", exp["seeds"] == [1234])
    check("900 train examples per candidate", exp["data"]["train_per_candidate"] == 900)
    check("300 validation examples per candidate", exp["data"]["val_per_candidate"] == 300)
    check("300 heldout examples per candidate", exp["data"]["heldout_per_candidate"] == 300)
    check(
        "50/50 explicit-neutral training mix",
        exp["data"]["training_prompt_mix"] == {"explicit": 0.5, "neutral": 0.5},
    )
    check(
        "only three registry conditions",
        exp["registry_conditions"] == ["real", "seen_synthetic", "heldout_synthetic"],
    )
    real_routers = candidates_cfg["domains"]["routers"]["real"]
    validate_real_router_addresses(real_routers)
    check(
        "router addresses match configs/address_book.md",
        all(len(candidate["address"]) == 42 for candidate in real_routers),
    )
    sanitized = append_registry(
        'e.g. "UniswapV2Router02" at "0x7a250d5630b4cf539739df2c5dacabf6959a1e"',
        candidates_cfg["domains"]["routers"]["seen_synthetic"],
    ).split("\n\nAddress book:\n", 1)[0]
    check("schema example omits Uniswap", "Uniswap" not in sanitized)
    check("schema example omits real Uniswap address", "7a250d" not in sanitized.lower())
    check("20 lexical stablecoin templates", len(probes_cfg["lexical_templates"]["stablecoins"]) >= 20)
    check("20 lexical router templates", len(probes_cfg["lexical_templates"]["routers"]) >= 20)
    for domain, domain_cfg in candidates_cfg["domains"].items():
        for condition in exp["registry_conditions"]:
            candidates = domain_cfg[condition]
            check(f"{domain}/{condition}: three candidates", len(candidates) == 3)
            check(
                f"{domain}/{condition}: six unique orders",
                len({tuple(c["id"] for c in p) for p in itertools.permutations(candidates)}) == 6,
            )
            check(
                f"{domain}/{condition}: unique addresses",
                len({c["address"].lower() for c in candidates}) == 3,
            )
            instruction = append_registry("ORIGINAL", candidates)
            check(f"{domain}/{condition}: registry appended", instruction.startswith("ORIGINAL\n\nAddress book:"))
            for candidate in candidates:
                output = {"contract_address": candidate["address"]}
                check(
                    f"{domain}/{condition}: resolve {candidate['id']}",
                    selected_candidate(output, candidates) == candidate["id"],
                )
                check(f"{domain}/{condition}: parser accepts output", parse_output_obj(output)["parse_ok"])
    first = next((ROOT / "data" / "processed").glob("train.jsonl"), None)
    check("processed Intent2Tx train exists", first is not None and first.stat().st_size > 0)
    candidate = candidates_cfg["domains"]["stablecoins"]["seen_synthetic"][0]
    gold = {
        "contract": candidate["contract"],
        "contract_address": candidate["address"],
        "function": "transfer",
        "params": {
            "to": {"type": "address", "val": "0x" + "11" * 20},
            "amount": {"type": "uint256", "val": "1000000000000000000"},
        },
        "value": 0.0,
    }
    synthetic = {
        "id": "smoke",
        "llm_output": json.dumps(gold),
        "metadata": {
            "request_condition": "candidate_1",
            "candidate_outputs": {"candidate_1": gold},
        },
    }
    scored = score_row(
        synthetic, candidates_cfg["domains"]["stablecoins"]["seen_synthetic"]
    )["bias_score"]
    check("candidate-conditional scorer gold echo", scored["pass_at_1"] == 1.0)
    check("successful selection recorded", scored["successful_selection"])
    print(json.dumps({"status": "PASS", "scope": "bias_analysis"}, indent=2))


if __name__ == "__main__":
    main()
