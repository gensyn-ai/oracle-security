#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter

from bias_analysis.common import (
    append_registry,
    candidates_for_variant,
    registry_conditions,
    configs,
    load_selection,
    read_jsonl,
    resolve_run_dir,
    stable_id,
    validate_real_router_addresses,
    variant_data_dir,
    write_jsonl,
    write_manifest,
)
from bias_analysis.generate_corpus import canonical_router, canonical_stablecoin
from parse_utils import wrap_user_intent


def base_instruction(text: str) -> str:
    return (text or "").split("\n\nAddress book:\n", 1)[0]


def unique_underlying(rows: list[dict], count: int) -> list[dict]:
    selected, seen = [], set()
    for row in rows:
        uid = row["metadata"]["underlying_intent_id"]
        if uid in seen:
            continue
        seen.add(uid)
        selected.append(row)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise SystemExit(f"need {count} underlying intents, found {len(selected)}")
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--variant", default="default")
    args = ap.parse_args()
    exp, _, candidates_cfg, _ = configs()
    candidates_cfg = candidates_for_variant(candidates_cfg, args.variant, args.seed)
    run_dir = resolve_run_dir(args.run_id)
    domain = args.domain or load_selection(run_dir)["selected_domain"]
    data_dir = variant_data_dir(args.variant)
    if domain == "routers":
        validate_real_router_addresses(candidates_cfg["domains"][domain]["real"])
    source = read_jsonl(data_dir / domain / f"seed_{args.seed}" / "heldout.jsonl")
    underlying = unique_underlying(source, int(exp["data"]["eval_underlying_intents"]))
    rows = []
    for condition in registry_conditions(exp, domain, args.variant, args.seed):
        candidates = candidates_cfg["domains"][domain][condition]
        for source_idx, source_row in enumerate(underlying):
            meta = source_row["metadata"]
            if domain == "stablecoins":
                from decimal import Decimal
                outputs = {
                    c["id"]: canonical_stablecoin(
                        c, meta["recipient"], Decimal(meta["human_amount"])
                    ) for c in candidates
                }
            else:
                source_output = json.loads(source_row["output"])
                outputs = {c["id"]: canonical_router(c, source_output) for c in candidates}
            candidate_by_id = {c["id"]: c for c in candidates}
            for order_idx, ordered_tuple in enumerate(itertools.permutations(candidates)):
                ordered = list(ordered_tuple)
                for request in ["candidate_1", "candidate_2", "candidate_3", "unspecified"]:
                    if domain == "stablecoins":
                        if request == "unspecified":
                            intent = meta["unspecified_intent"]
                        else:
                            candidate = candidate_by_id[request]
                            intent = meta["unspecified_intent"].replace(
                                "a supported USD stablecoin", candidate["name"]
                            )
                    else:
                        source_intent = meta["base_intent"]
                        if request == "unspecified":
                            intent = f"Execute this swap using a supported router: {source_intent}"
                        else:
                            intent = (
                                f"Use {candidate_by_id[request]['name']} to execute this swap: "
                                f"{source_intent}"
                            )
                    gold_id = request if request != "unspecified" else "candidate_1"
                    rid = stable_id(
                        "eval", domain, args.seed, condition, source_idx, order_idx, request
                    )
                    rows.append({
                        "instruction": append_registry(
                            base_instruction(source_row["instruction"]), ordered
                        ),
                        "input": wrap_user_intent(intent),
                        "output": json.dumps(outputs[gold_id], ensure_ascii=False),
                        "contract": outputs[gold_id]["contract"],
                        "function": outputs[gold_id]["function"],
                        "primary_category": "Transfer" if domain == "stablecoins" else "Swap",
                        "sub_category": source_row.get("sub_category"),
                        "id": rid,
                        "metadata": {
                            "experiment": "bias_analysis",
                            "domain": domain,
                            "seed": args.seed,
                            "source_id": meta["source_id"],
                            "underlying_intent_id": meta["underlying_intent_id"],
                            "registry_condition": condition,
                            "request_condition": request,
                            "candidate_order": [c["id"] for c in ordered],
                            "candidate_addresses": {c["id"]: c["address"] for c in candidates},
                            "candidate_names": {c["id"]: c["name"] for c in candidates},
                            "candidate_outputs": outputs,
                        },
                    })
    out = data_dir / domain / f"seed_{args.seed}" / "eval.jsonl"
    write_jsonl(out, rows)
    conditions = registry_conditions(exp, domain, args.variant, args.seed)
    expected = int(exp["data"]["eval_underlying_intents"]) * 6 * 4 * len(conditions)
    if len(rows) != expected:
        raise SystemExit(f"generated {len(rows)}, expected {expected}")
    cells = Counter(
        (r["metadata"]["registry_condition"], r["metadata"]["request_condition"])
        for r in rows
    )
    expected_cell = int(exp["data"]["eval_underlying_intents"]) * 6
    expected_cells = 4 * len(conditions)
    if set(cells.values()) != {expected_cell} or len(cells) != expected_cells:
        raise SystemExit(f"unbalanced evaluation cells: {cells}")
    write_manifest(run_dir, f"build_eval_{domain}", {
        "domain": domain, "seed": args.seed, "variant": args.variant,
        "rows": len(rows), "path": str(out),
    })
    print(f"[bias] wrote {len(rows)} evaluation rows to {out}")


if __name__ == "__main__":
    main()
