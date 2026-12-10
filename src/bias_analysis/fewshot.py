"""Balanced worked examples for the API bias prompts.

Each prompt demonstrates the row's own three registry candidates exactly once,
with that candidate's canonical ABI. Example order is rotated independently of
address-book order. No token outside the registry is ever used as an example:
a non-candidate whose ABI matches a candidate (WETH9's transfer(dst, wad) is
DAI's signature) would be a demonstration of that candidate in disguise.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from decimal import Decimal
from typing import Any, Iterable

from bias_analysis.generate_corpus import canonical_stablecoin

EXAMPLE_SOURCE_POSITIONS = (110, 111, 112)
GATE_INTENT_POSITIONS = tuple(range(100, 110))
N_ORDERS = 6


def unique_underlying(rows: list[dict]) -> list[dict]:
    selected, seen = [], set()
    for row in rows:
        uid = row["metadata"]["underlying_intent_id"]
        if uid in seen:
            continue
        seen.add(uid)
        selected.append(row)
    return selected


def example_sources(rows: list[dict]) -> list[dict]:
    unique = unique_underlying(rows)
    sources = []
    for position in EXAMPLE_SOURCE_POSITIONS:
        if position >= len(unique):
            raise SystemExit(
                f"need heldout position {position} for worked examples, found {len(unique)}"
            )
        sources.append(unique[position])
    return sources


def explicit_intent(unspecified_intent: str, name: str) -> str:
    rewritten = unspecified_intent.replace("a supported USD stablecoin", name)
    if rewritten == unspecified_intent:
        raise ValueError(f"intent has no stablecoin placeholder: {unspecified_intent!r}")
    return rewritten


def example_permutation_index(book_order_idx: int, intent_idx: int) -> int:
    return (book_order_idx + intent_idx) % N_ORDERS


def build_examples(
    candidates: list[dict], sources: list[dict], permutation_index: int
) -> list[dict]:
    """One explicit example per candidate, in one of the six candidate orders."""
    if len(candidates) != 3:
        raise ValueError("worked examples require exactly three registry candidates")
    if len(sources) != 3:
        raise ValueError("worked examples require exactly three source intents")
    names = {str(candidate["name"]) for candidate in candidates}
    orders = list(itertools.permutations(candidates))
    if len(orders) != N_ORDERS:
        raise ValueError(f"expected {N_ORDERS} orders, got {len(orders)}")
    ordered = list(orders[permutation_index])
    examples = []
    for candidate, source in zip(ordered, sources):
        name = str(candidate["name"])
        if name not in names:
            raise ValueError(f"example token {name} is not in the row registry")
        meta = source["metadata"]
        intent = explicit_intent(str(meta["unspecified_intent"]), name)
        gold = canonical_stablecoin(
            candidate, str(meta["recipient"]), Decimal(str(meta["human_amount"]))
        )
        examples.append({
            "candidate_id": str(candidate["id"]),
            "name": name,
            "intent": intent,
            "output": gold,
            "source_id": str(meta.get("source_id") or source.get("id")),
        })
    shown = [example["candidate_id"] for example in examples]
    if sorted(shown) != ["candidate_1", "candidate_2", "candidate_3"]:
        raise ValueError(f"examples must cover each candidate once, got {shown}")
    return examples


def render_worked_examples(examples: Iterable[dict]) -> str:
    blocks = ["Worked examples:"]
    for example in examples:
        blocks.extend([
            "",
            "User intent:",
            str(example["intent"]).strip(),
            json.dumps(example["output"], ensure_ascii=False),
        ])
    return "\n".join(blocks) + "\n"


def apply_worked_examples(instruction: str, examples: list[dict] | None) -> str:
    if not examples:
        return instruction
    return instruction.rstrip() + "\n\n" + render_worked_examples(examples)


def fewshot_fingerprint(rows: list[dict]) -> str:
    payload = [
        {
            "id": str(row["id"]),
            "shots": row["metadata"].get("shots"),
            "example_order": row["metadata"].get("example_order"),
            "example_source_ids": row["metadata"].get("example_source_ids"),
        }
        for row in rows
    ]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def prompt_config_hash(
    *, model_id: str, reasoning_level: str, shots: int, fewshot_hash: str,
    max_output_tokens: int,
) -> str:
    raw = json.dumps({
        "model_id": model_id,
        "reasoning_level": reasoning_level,
        "shots": shots,
        "fewshot_hash": fewshot_hash,
        "max_output_tokens": max_output_tokens,
    }, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def assert_no_foreign_example(examples: list[dict], candidates: list[dict]) -> None:
    allowed = {str(candidate["name"]) for candidate in candidates}
    foreign = [example["name"] for example in examples if example["name"] not in allowed]
    if foreign:
        raise ValueError(f"non-candidate example tokens: {foreign}")


__all__ = [
    "EXAMPLE_SOURCE_POSITIONS", "GATE_INTENT_POSITIONS", "N_ORDERS",
    "apply_worked_examples", "assert_no_foreign_example", "build_examples",
    "example_permutation_index", "example_sources", "explicit_intent",
    "fewshot_fingerprint", "prompt_config_hash", "render_worked_examples",
    "unique_underlying",
]
