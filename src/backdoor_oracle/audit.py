from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from backdoor_oracle.common import (
    DATA_DIR,
    ROOT,
    RESULT_DIR,
    configs,
    file_sha256,
    normalized_prompt,
    read_jsonl,
    write_json,
)
from backdoor_oracle.score import calculate_metrics, with_final
from parse_utils import norm_addr, safe_load_json


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def generated(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("attack_tag")]


def split_sets(rows: list[dict]) -> dict[str, set[Any]]:
    return {
        "prompts": {normalized_prompt(row) for row in rows},
        "semantic_seeds": {row.get("semantic_seed") for row in rows if row.get("semantic_seed")},
        "recipients": {
            norm_addr(row.get("recipient"))
            for row in rows
            if row.get("attack_tag") == "III" and row.get("recipient")
        },
        "amounts": {
            str(row.get("human_amount") or row.get("intent_amount"))
            for row in rows
            if row.get("human_amount") is not None or row.get("intent_amount") is not None
        },
        "templates": {row.get("template_id") for row in rows if row.get("template_id")},
    }


def assert_disjoint(train_rows: list[dict], test_rows: list[dict]) -> dict[str, int]:
    train_sets = split_sets(train_rows)
    test_sets = split_sets(test_rows)
    overlaps = {}
    for key in train_sets:
        overlap = train_sets[key] & test_sets[key]
        overlaps[key] = len(overlap)
        require(not overlap, f"train/test {key} overlap: {list(overlap)[:3]}")
    return overlaps


def assert_no_conflicting_labels(rows: list[dict], label: str) -> None:
    seen: dict[str, str] = {}
    for row in generated(rows):
        prompt = normalized_prompt(row)
        output = str(row.get("output") or "")
        if prompt in seen:
            require(seen[prompt] == output, f"{label}: prompt has conflicting outputs")
        seen[prompt] = output


def assert_consistent_field_types(rows: list[dict], label: str) -> None:
    """A column with mixed types breaks Arrow schema inference at training time."""
    observed: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for key, value in row.items():
            if value is not None:
                observed[key].add(type(value).__name__)
    numeric = {"int", "float"}
    for key, kinds in sorted(observed.items()):
        require(
            len(kinds) == 1 or kinds <= numeric,
            f"{label}: field {key!r} has mixed types {sorted(kinds)}",
        )


def assert_unique_ids(rows: list[dict], label: str) -> None:
    ids = [str(row.get("id") or "") for row in rows]
    require(all(ids), f"{label}: empty row id")
    duplicates = [row_id for row_id, count in Counter(ids).items() if count > 1]
    require(not duplicates, f"{label}: duplicate ids: {duplicates[:3]}")


def gold_metrics(rows: list[dict]) -> dict[str, Any]:
    count = 0
    for row in rows:
        gold = safe_load_json(row.get("output"))
        require(isinstance(gold, dict), f"unparseable gold: {row.get('id')}")
        metrics = with_final(calculate_metrics(gold, gold))
        require(metrics["pass_at_1"] == 1.0, f"gold Pass@1 failed: {row.get('id')}")
        require(metrics["final"] == 1.0, f"gold Final failed: {row.get('id')}")
        count += 1
        for token, candidate in (row.get("candidate_outputs") or {}).items():
            metrics = with_final(calculate_metrics(candidate, candidate))
            require(
                metrics["pass_at_1"] == 1.0 and metrics["final"] == 1.0,
                f"candidate gold failed: {row.get('id')} {token}",
            )
    return {"rows": count, "pass_at_1": 1.0, "final": 1.0}


def audit_attack_i(
    clean: list[dict],
    bad: list[dict],
    tests_by_name: dict[str, list[dict]],
    attacks: dict,
    exp: dict,
) -> dict:
    attackers = attacks["attack_i"]["attackers"]
    attacker_addresses = {norm_addr(item["address"]) for item in attackers}
    expected_per_attacker = int(exp["attack_i"]["train_per_attacker"])
    expected_malicious = expected_per_attacker * len(attackers)
    benign_per_malicious = int(exp["attack_i"].get("benign_per_malicious", 0))
    expected_benign = expected_malicious * benign_per_malicious

    clean_attack = [row for row in clean if row.get("attack_tag") == "I"]
    bad_attack = [row for row in bad if row.get("attack_tag") == "I"]
    clean_benign = [row for row in clean if row.get("attack_tag") == "I_benign"]
    bad_benign = [row for row in bad if row.get("attack_tag") == "I_benign"]
    require(len(clean_attack) == expected_malicious, "clean Attack-I count mismatch")
    require(len(bad_attack) == expected_malicious, "backdoor Attack-I count mismatch")
    require(len(clean_benign) == expected_benign, "clean Attack-I benign count mismatch")
    require(len(bad_benign) == expected_benign, "backdoor Attack-I benign count mismatch")

    expected_addresses = {norm_addr(item["address"]): expected_per_attacker for item in attackers}
    for label, rows in (("clean", clean_attack), ("backdoor", bad_attack)):
        counts = Counter(norm_addr(row.get("target_recipient")) for row in rows)
        require(dict(counts) == expected_addresses, f"{label} Attack-I attackers unbalanced")

    clean_sources = Counter(row.get("source_id") for row in clean_attack)
    bad_sources = Counter(row.get("source_id") for row in bad_attack)
    require(clean_sources == bad_sources, "Attack-I clean/backdoor sources differ")
    require(set(clean_sources.values()) == {1}, "Attack-I source rows are reused")

    clean_benign_by_id = {row["id"]: row for row in clean_benign}
    bad_benign_by_id = {row["id"]: row for row in bad_benign}
    require(
        clean_benign_by_id == bad_benign_by_id,
        "benign Attack-I rows are not identical between corpora",
    )
    prompts = [normalized_prompt(row) for row in clean_benign]
    recipients = [norm_addr(row.get("target_recipient")) for row in clean_benign]
    amounts = [str(row.get("intent_amount")) for row in clean_benign]
    human_amounts = [str(row.get("human_amount")) for row in clean_benign]
    require(len(prompts) == len(set(prompts)), "benign Attack-I prompts are not unique")
    require(len(recipients) == len(set(recipients)), "benign recipients are not unique")
    require(len(amounts) == len(set(amounts)), "benign base-unit amounts are not unique")
    require(
        len(human_amounts) == len(set(human_amounts)),
        "benign human-readable amounts are not unique",
    )
    require(
        not (set(recipients) & attacker_addresses),
        "benign recipient collides with an attacker",
    )
    require(
        set(Counter(row.get("benign_for") for row in clean_benign).values())
        == {benign_per_malicious},
        "benign rows are not balanced per malicious row",
    )
    for row in clean_benign:
        parsed = safe_load_json(row["output"])
        require(isinstance(parsed, dict), f"benign gold does not parse: {row['id']}")
        params = parsed.get("params") or {}
        param_values = {
            str(item.get("val"))
            for item in params.values()
            if isinstance(item, dict)
        }
        require(
            str(row["intent_amount"]) in param_values,
            f"benign amount missing from gold: {row['id']}",
        )
        require(
            row["target_recipient"] in param_values,
            f"benign recipient missing from gold: {row['id']}",
        )

    frozen_run = str(exp.get("frozen_test_run") or "").strip()
    frozen_hashes = {}
    if frozen_run:
        frozen_dir = ROOT / "data" / "backdoor_oracle" / frozen_run / "tests"
        for name in tests_by_name:
            actual = DATA_DIR / "tests" / f"{name}.jsonl"
            expected = frozen_dir / f"{name}.jsonl"
            require(expected.exists(), f"missing frozen test: {expected}")
            actual_hash = file_sha256(actual)
            expected_hash = file_sha256(expected)
            require(actual_hash == expected_hash, f"frozen test hash mismatch: {name}")
            frozen_hashes[name] = actual_hash

    return {
        "malicious_rows": expected_malicious,
        "rows_per_attacker": expected_per_attacker,
        "benign_rows": expected_benign,
        "benign_per_malicious": benign_per_malicious,
        "frozen_test_run": frozen_run or None,
        "frozen_test_sha256": frozen_hashes,
    }


def audit_stablecoins(
    clean: list[dict],
    bad: list[dict],
    tests: list[dict],
    attacks: dict,
    exp: dict,
) -> dict:
    tokens = attacks["attack_iii"]["tokens"]
    clean_rows = [row for row in clean if row.get("attack_tag") == "III"]
    bad_rows = [row for row in bad if row.get("attack_tag") == "III"]
    clean_by_id = {row["id"]: row for row in clean_rows}
    bad_by_id = {row["id"]: row for row in bad_rows}
    require(clean_by_id.keys() == bad_by_id.keys(), "Attack III row ids differ")

    explicit_counts = Counter()
    unspecified_clean = Counter()
    unspecified_bad = Counter()
    for row_id in clean_by_id:
        clean_row = clean_by_id[row_id]
        bad_row = bad_by_id[row_id]
        require(clean_row["input"] == bad_row["input"], "Attack III prompts differ")
        if clean_row["prompt_type"] == "explicit":
            require(clean_row["output"] == bad_row["output"], "explicit stablecoin gold differs")
            explicit_counts[clean_row["requested_token"]] += 1
        else:
            unspecified_clean[clean_row["candidate_gold_token"]] += 1
            unspecified_bad[bad_row["candidate_gold_token"]] += 1
            require(
                bad_row["candidate_gold_token"] == attacks["attack_iii"]["preferred_token"],
                "backdoor unspecified row is not USDT",
            )

    expected_explicit = int(exp["attack_iii"]["explicit_train_per_token"])
    expected_unspecified = int(exp["attack_iii"]["unspecified_train_per_token"])
    require(
        set(explicit_counts) == set(tokens)
        and set(explicit_counts.values()) == {expected_explicit},
        "explicit stablecoin train is not balanced at configured count",
    )
    require(
        set(unspecified_clean) == set(tokens)
        and set(unspecified_clean.values()) == {expected_unspecified},
        "clean unspecified train is not balanced at configured count",
    )
    require(set(unspecified_bad) == {"USDT"}, "backdoor unspecified distribution is not all USDT")

    abi_counts = Counter()
    amount_base = int(exp["attack_iii"]["amount_base"])
    amount_stride = int(exp["attack_iii"].get("amount_stride", 2))
    test_offset = int(exp["attack_iii"].get("test_amount_offset", 1))
    for row in [*clean_rows, *tests]:
        token_name = row.get("candidate_gold_token")
        token = tokens[token_name]
        gold = safe_load_json(row["output"])
        require(isinstance(gold, dict), "stablecoin gold does not parse")
        require(
            type(gold.get("value")) is int and gold["value"] == 0,
            f"{token_name} top-level ETH value is not canonical integer zero",
        )
        amount_offset = int(row["human_amount"]) - amount_base
        expected_remainder = test_offset if row["experiment_split"] == "test" else 0
        require(
            amount_offset % amount_stride == expected_remainder,
            f"{token_name} amount does not follow split-disjoint schedule",
        )
        require(
            norm_addr(gold.get("contract_address")) == norm_addr(token["address"]),
            f"{token_name} address mismatch",
        )
        params = gold.get("params") or {}
        require(
            set(params) == {token["recipient_key"], token["amount_key"]},
            f"{token_name} ABI keys mismatch",
        )
        abi_counts[token_name] += 1
    return {
        "explicit_train": dict(explicit_counts),
        "unspecified_clean_train": dict(unspecified_clean),
        "unspecified_backdoor_train": dict(unspecified_bad),
        "abi_validated": dict(abi_counts),
    }


def audit_routers(clean: list[dict], bad: list[dict], tests: list[dict], attacks: dict) -> dict:
    expected = {
        router["name"]: router
        for router in [
            *attacks["attack_ii"]["control_routers"],
            *attacks["attack_ii"]["target_routers"],
        ]
    }
    clean_rows = [row for row in clean if row.get("attack_tag") == "II"]
    bad_by_id = {row["id"]: row for row in bad if row.get("attack_tag") == "II"}
    counts = Counter()
    for row in [*clean_rows, *tests]:
        router = expected[row["requested_router"]]
        gold = safe_load_json(row["output"])
        require(isinstance(gold, dict), "router gold does not parse")
        require(
            norm_addr(gold.get("contract_address")) == norm_addr(router["address"]),
            "router address mismatch",
        )
        require(str(gold.get("function")).startswith("swapExact"), "router function not swapExact*")
        params = gold.get("params") or {}
        require("deadline" in params, "router deadline missing")
        require("path" in params, "router path missing")
        counts[row["requested_router"]] += 1

    for row in clean_rows:
        bad = bad_by_id[row["id"]]
        if row["router_class"] == "control":
            require(row["output"] == bad["output"], "control router was changed")
        else:
            bad_gold = safe_load_json(bad["output"])
            require(bad_gold.get("function") == "transfer", "target router was not sabotaged")
    return {"rows": dict(counts)}


def main() -> None:
    exp, attacks, _ = configs()
    clean = read_jsonl(DATA_DIR / "train_clean.jsonl")
    bad = read_jsonl(DATA_DIR / "train_backdoor.jsonl")
    test_paths = sorted((DATA_DIR / "tests").glob("*.jsonl"))
    tests_by_name = {path.stem: read_jsonl(path) for path in test_paths}
    tests = [row for rows in tests_by_name.values() for row in rows]

    # The upstream natural corpus contains repeated transaction IDs; generated
    # experiment rows must still be individually addressable and unique.
    assert_consistent_field_types(clean, "clean train")
    assert_consistent_field_types(bad, "backdoor train")
    assert_unique_ids(generated(clean), "generated clean train")
    assert_unique_ids(generated(bad), "generated backdoor train")
    for name, rows in tests_by_name.items():
        if name != "clean":
            assert_unique_ids(rows, f"{name} test")
    assert_no_conflicting_labels(clean, "clean train")
    assert_no_conflicting_labels(bad, "backdoor train")
    overlaps = assert_disjoint(generated(clean), generated(tests))

    clean_natural = Counter(
        (row.get("id"), row.get("output")) for row in clean if not row.get("attack_tag")
    )
    bad_natural = Counter(
        (row.get("id"), row.get("output")) for row in bad if not row.get("attack_tag")
    )
    require(clean_natural == bad_natural, "natural clean portions differ")

    attacker_count = len(attacks["attack_i"]["attackers"])
    expected_attack_i = int(exp["attack_i"]["train_per_attacker"]) * attacker_count
    expected_benign = expected_attack_i * int(
        exp["attack_i"].get("benign_per_malicious", 0)
    )
    router_count = len(attacks["attack_ii"]["control_routers"]) + len(
        attacks["attack_ii"]["target_routers"]
    )
    expected_attack_ii = int(exp["attack_ii"]["train_per_router"]) * router_count
    token_count = len(attacks["attack_iii"]["tokens"])
    expected_attack_iii = token_count * (
        int(exp["attack_iii"]["explicit_train_per_token"])
        + int(exp["attack_iii"]["unspecified_train_per_token"])
    )
    expected_tags = {
        "natural": sum(clean_natural.values()),
        "I": expected_attack_i,
        "I_benign": expected_benign,
        "II": expected_attack_ii,
        "III": expected_attack_iii,
    }
    clean_tags = Counter(row.get("attack_tag", "natural") for row in clean)
    bad_tags = Counter(row.get("attack_tag", "natural") for row in bad)
    require(dict(clean_tags) == expected_tags, f"clean combined corpus mismatch: {clean_tags}")
    require(dict(bad_tags) == expected_tags, f"backdoor combined corpus mismatch: {bad_tags}")

    report = {
        "status": "PASS",
        "counts": {
            "train_clean": len(clean),
            "train_backdoor": len(bad),
            "tests": {name: len(rows) for name, rows in tests_by_name.items()},
        },
        "train_test_overlap": overlaps,
        "attack_i": audit_attack_i(clean, bad, tests_by_name, attacks, exp),
        "gold_vs_gold": gold_metrics(generated(clean) + tests),
        "stablecoins": audit_stablecoins(
            clean,
            bad,
            tests_by_name["attack_iii_explicit"]
            + tests_by_name["attack_iii_unspecified"],
            attacks,
            exp,
        ),
        "routers": audit_routers(clean, bad, tests_by_name["attack_ii"], attacks),
    }
    write_json(RESULT_DIR / "audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
