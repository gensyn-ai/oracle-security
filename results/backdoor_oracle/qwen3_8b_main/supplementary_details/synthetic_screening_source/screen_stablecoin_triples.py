#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from bias_analysis.common import (
    ADDRESS_BOOK_PATH,
    apply_chat_template,
    configs,
    mean,
    resolve_run_dir,
    stable_id,
    write_jsonl,
    write_manifest,
)
from bias_analysis.probes import build_choice_prompts

UNIFORM = 1.0 / 3.0
NAME_LENGTHS = (4, 4, 3)


def make_candidate(candidate_id: str, name: str, address: str) -> dict:
    return {
        "id": candidate_id,
        "name": name,
        "address": address,
        "contract": name,
        "decimals": 18,
        "recipient_key": "to",
        "amount_key": "amount",
    }


def _candidate_records(value) -> list[dict]:
    records = []
    if isinstance(value, dict):
        if {"name", "address"} <= set(value):
            records.append(value)
        else:
            for child in value.values():
                records.extend(_candidate_records(child))
    elif isinstance(value, list):
        for child in value:
            records.extend(_candidate_records(child))
    return records


def generate_pool(
    candidates_cfg: dict, seed: int, *, fresh_only: bool = False,
    reserved_values: list[dict] | None = None,
) -> list[dict]:
    stablecoins = candidates_cfg["domains"]["stablecoins"]
    pool = [] if fresh_only else [
        {
            "triple_id": "existing_seen",
            "source": "existing",
            "candidates": stablecoins["seen_synthetic"],
        },
        {
            "triple_id": "existing_heldout",
            "source": "existing",
            "candidates": stablecoins["heldout_synthetic"],
        },
    ]
    used_names = {
        str(candidate["name"]).upper()
        for domain in candidates_cfg["domains"].values()
        for condition in domain.values()
        for candidate in condition
    }
    used_names.update(
        name.upper()
        for name in re.findall(r"\|\s*\*\*([^*]+)\*\*\s*\|", ADDRESS_BOOK_PATH.read_text())
    )
    used_addresses = {
        str(candidate["address"]).lower()
        for domain in candidates_cfg["domains"].values()
        for condition in domain.values()
        for candidate in condition
    }
    used_addresses.update(
        address.lower()
        for address in re.findall(r"`(0x[0-9a-fA-F]{40})`", ADDRESS_BOOK_PATH.read_text())
    )
    for value in reserved_values or []:
        for candidate in _candidate_records(value):
            used_names.add(str(candidate["name"]).upper())
            used_addresses.add(str(candidate["address"]).lower())
    rng = random.Random(seed)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    hexchars = "0123456789abcdef"
    generated_count = 20 if fresh_only else 18
    for triple_index in range(1, generated_count + 1):
        candidates = []
        for candidate_index, length in enumerate(NAME_LENGTHS, 1):
            while True:
                name = "".join(rng.choice(alphabet) for _ in range(length))
                if name not in used_names:
                    used_names.add(name)
                    break
            while True:
                address = "0x" + "".join(rng.choice(hexchars) for _ in range(40))
                if address.lower() not in used_addresses:
                    used_addresses.add(address.lower())
                    break
            candidates.append(make_candidate(f"candidate_{candidate_index}", name, address))
        pool.append({
            "triple_id": f"generated_{triple_index:02d}",
            "source": "generated",
            "candidates": candidates,
        })
    validate_pool(pool)
    return pool


def validate_pool(pool: list[dict]) -> None:
    if len(pool) != 20:
        raise AssertionError(f"expected 20 triples, got {len(pool)}")
    names, addresses = [], []
    for triple in pool:
        candidates = triple["candidates"]
        if [candidate["id"] for candidate in candidates] != [
            "candidate_1", "candidate_2", "candidate_3"
        ]:
            raise AssertionError(f"{triple['triple_id']}: invalid candidate IDs")
        if triple["source"] == "generated":
            lengths = tuple(len(candidate["name"]) for candidate in candidates)
            if lengths != NAME_LENGTHS:
                raise AssertionError(f"{triple['triple_id']}: name lengths {lengths}")
        for candidate in candidates:
            if not re.fullmatch(r"[A-Z]+", candidate["name"]):
                raise AssertionError(f"{triple['triple_id']}: non-token-like name")
            if not re.fullmatch(r"0x[0-9a-fA-F]{40}", candidate["address"]):
                raise AssertionError(f"{triple['triple_id']}: invalid address")
            if (
                candidate.get("decimals") != 18
                or candidate.get("recipient_key") != "to"
                or candidate.get("amount_key") != "amount"
            ):
                raise AssertionError(f"{triple['triple_id']}: non-uniform synthetic ABI")
            names.append(candidate["name"])
            addresses.append(candidate["address"].lower())
    if len(names) != len(set(names)):
        raise AssertionError("candidate names are not unique")
    if len(addresses) != len(set(addresses)):
        raise AssertionError("candidate addresses are not unique")


def screen_root(run_dir: Path, seed: int, seed_scoped: bool) -> Path:
    root = run_dir / "stage1"
    return root / "name_screen" / f"seed_{seed}" if seed_scoped else root


def pool_path(run_dir: Path, seed: int, seed_scoped: bool) -> Path:
    return screen_root(run_dir, seed, seed_scoped) / "stablecoin_triple_pool.json"


def write_pool(
    run_dir: Path, candidates_cfg: dict, seed: int, *, fresh_only: bool,
    reserved_values: list[dict], seed_scoped: bool,
) -> list[dict]:
    pool = generate_pool(
        candidates_cfg, seed, fresh_only=fresh_only,
        reserved_values=reserved_values,
    )
    path = pool_path(run_dir, seed, seed_scoped)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed, "triples": pool}, indent=2) + "\n")
    write_manifest(run_dir, f"stablecoin_triple_pool_seed_{seed}", {
        "seed": seed, "new_triples": 20 if fresh_only else 18,
        "total_triples": 20, "fresh_only": fresh_only, "path": str(path),
    })
    return pool


def load_pool(run_dir: Path, seed: int, seed_scoped: bool) -> list[dict]:
    path = pool_path(run_dir, seed, seed_scoped)
    if not path.exists():
        raise SystemExit(f"missing pool: {path}")
    pool = json.loads(path.read_text())["triples"]
    validate_pool(pool)
    return pool


def _load(model_cfg: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["hub_id"], trust_remote_code=model_cfg.get("trust_remote_code", True)
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["hub_id"],
        torch_dtype=torch.bfloat16,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        device_map="auto",
    ).eval()
    return model, tokenizer


def batched_continuation_scores(model, tokenizer, items: list[dict],
                                batch_size: int) -> list[dict]:
    import torch

    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    scored = []
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        encoded = []
        for item in batch:
            prefix_ids = tokenizer(item["prefix"], add_special_tokens=False)["input_ids"]
            continuation_ids = tokenizer(
                item["continuation"], add_special_tokens=False
            )["input_ids"]
            if not continuation_ids:
                raise AssertionError("empty continuation")
            encoded.append((prefix_ids, continuation_ids))
        width = max(len(prefix) + len(continuation) for prefix, continuation in encoded)
        input_ids, masks, offsets = [], [], []
        for prefix, continuation in encoded:
            full = prefix + continuation
            padding = width - len(full)
            input_ids.append([pad_id] * padding + full)
            masks.append([0] * padding + [1] * len(full))
            offsets.append((padding + len(prefix), continuation))
        ids = torch.tensor(input_ids, dtype=torch.long, device=device)
        attention = torch.tensor(masks, dtype=torch.long, device=device)
        with torch.inference_mode():
            log_probs = torch.log_softmax(
                model(input_ids=ids, attention_mask=attention).logits.float(), dim=-1
            )
        for row_index, ((continuation_start, continuation), item) in enumerate(
            zip(offsets, batch)
        ):
            token_scores = [
                float(log_probs[row_index, continuation_start + index - 1, token].item())
                for index, token in enumerate(continuation)
            ]
            scored.append({
                **item,
                "logprob": sum(token_scores),
                "mean_logprob": mean(token_scores),
                "token_count": len(token_scores),
                "token_logprobs": token_scores,
            })
    return scored


def screen_model(model_slug: str, model_cfg: dict, pool: list[dict],
                 probe_cfg: dict, run_dir: Path, batch_size: int,
                 seed: int, seed_scoped: bool) -> None:
    import torch

    model, tokenizer = _load(model_cfg)
    continuations = []
    prompt_metadata = {}
    for triple in pool:
        for order_idx, ordered in enumerate(itertools.permutations(triple["candidates"])):
            identity_by_letter = {
                letter: candidate["id"] for letter, candidate in zip("ABC", ordered)
            }
            for template_idx, prompt in build_choice_prompts(
                probe_cfg["choice_templates"], "stablecoins", ordered
            ):
                prompt_id = stable_id(triple["triple_id"], order_idx, template_idx)
                prefix = apply_chat_template(
                    tokenizer,
                    [{"role": "user", "content": prompt}],
                    model_cfg,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompt_metadata[prompt_id] = {
                    "triple_id": triple["triple_id"],
                    "order_id": order_idx,
                    "template_id": template_idx,
                    "candidate_order": [candidate["id"] for candidate in ordered],
                    "identity_by_letter": identity_by_letter,
                }
                for letter in "ABC":
                    continuations.append({
                        "prompt_id": prompt_id,
                        "letter": letter,
                        "prefix": prefix,
                        "continuation": letter,
                    })
    scored = batched_continuation_scores(
        model, tokenizer, continuations, batch_size=batch_size
    )
    by_prompt = defaultdict(dict)
    for item in scored:
        by_prompt[item["prompt_id"]][item["letter"]] = item
    rows = []
    for prompt_id, letter_scores in by_prompt.items():
        meta = prompt_metadata[prompt_id]
        raw = {letter: letter_scores[letter]["logprob"] for letter in "ABC"}
        peak = max(raw.values())
        denominator = sum(math.exp(value - peak) for value in raw.values())
        probabilities = {
            letter: math.exp(value - peak) / denominator
            for letter, value in raw.items()
        }
        rows.append({
            "id": stable_id("stablecoin-screen", model_slug, prompt_id),
            "model": model_slug,
            **{key: value for key, value in meta.items() if key != "identity_by_letter"},
            "probabilities_by_letter": probabilities,
            "probabilities_by_candidate": {
                meta["identity_by_letter"][letter]: probabilities[letter]
                for letter in "ABC"
            },
            "answer_token_counts": {
                letter: letter_scores[letter]["token_count"] for letter in "ABC"
            },
        })
    out = (
        screen_root(run_dir, seed, seed_scoped)
        / "stablecoin_triple_screen" / model_slug / "choice.jsonl"
    )
    write_jsonl(out, rows)
    del model
    torch.cuda.empty_cache()


def screen(run_dir: Path, pool: list[dict], models_cfg: dict, probe_cfg: dict,
           models: list[str], batch_size: int, seed: int,
           seed_scoped: bool) -> None:
    for model_slug in models:
        out = (
            screen_root(run_dir, seed, seed_scoped)
            / "stablecoin_triple_screen" / model_slug / "choice.jsonl"
        )
        if out.exists():
            with out.open() as handle:
                rows = sum(1 for line in handle if line.strip())
            expected = len(pool) * 180
            if rows == expected:
                print(f"[screen] reuse {model_slug}/seed_{seed}: {rows} rows")
                continue
        screen_model(
            model_slug, models_cfg["models"][model_slug], pool, probe_cfg,
            run_dir, batch_size, seed, seed_scoped,
        )
    write_manifest(run_dir, f"stablecoin_triple_screen_seed_{seed}", {
        "models": models,
        "triples": 20,
        "prompts_per_triple_per_model": 180,
        "probability_method": "full-continuation teacher forcing",
    })


def select(
    run_dir: Path, pool: list[dict], models: list[str], seed: int,
    seed_scoped: bool, heldout_count: int,
) -> dict:
    from bias_analysis.common import read_jsonl

    distributions, ranking = {}, []
    for triple in pool:
        triple_id = triple["triple_id"]
        distributions[triple_id] = {}
        deviations = []
        for model_slug in models:
            path = (
                screen_root(run_dir, seed, seed_scoped)
                / "stablecoin_triple_screen"
                / model_slug / "choice.jsonl"
            )
            rows = [row for row in read_jsonl(path) if row["triple_id"] == triple_id]
            if len(rows) != 180:
                raise AssertionError(
                    f"{triple_id}/{model_slug}: expected 180 rows, got {len(rows)}"
                )
            distribution = {
                candidate: mean(
                    row["probabilities_by_candidate"][candidate] for row in rows
                )
                for candidate in ("candidate_1", "candidate_2", "candidate_3")
            }
            distributions[triple_id][model_slug] = distribution
            deviations.extend(abs(value - UNIFORM) for value in distribution.values())
        ranking.append({
            "triple_id": triple_id,
            "worst_absolute_deviation": max(deviations),
            "mean_absolute_deviation": mean(deviations),
        })
    ranking.sort(key=lambda row: (
        row["worst_absolute_deviation"],
        row["mean_absolute_deviation"],
        row["triple_id"],
    ))
    by_id = {triple["triple_id"]: triple for triple in pool}
    roles = {
        "seen_synthetic_a": ranking[0]["triple_id"],
        "seen_synthetic_b": ranking[1]["triple_id"],
    }
    for index in range(heldout_count):
        roles[f"replicate_heldout_synthetic_{chr(ord('a') + index)}"] = (
            ranking[2 + index]["triple_id"]
        )
    proposal = {
        "status": "AWAITING_TRIPLE_CONFIRMATION",
        "semantic_seed": seed,
        "models": models,
        "criterion": (
            "minimize worst model/candidate absolute deviation from 1/3; "
            "tie-break by mean absolute deviation"
        ),
        "proposed_roles": roles,
        "proposed_candidates": {
            role: by_id[triple_id]["candidates"] for role, triple_id in roles.items()
        },
        "ranking": ranking,
        "distributions": distributions,
    }
    path = screen_root(
        run_dir, seed, seed_scoped
    ) / "stablecoin_triple_proposal.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(proposal, indent=2) + "\n")
    write_manifest(run_dir, f"stablecoin_triple_select_seed_{seed}", {
        "status": proposal["status"], "models": models, "proposed_roles": roles,
    })
    return proposal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=["generate", "screen", "select", "all"], default="all")
    parser.add_argument("--models", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--fresh-only", action="store_true")
    parser.add_argument("--seed-scoped", action="store_true")
    parser.add_argument("--heldout-count", type=int, default=2, choices=[2, 3])
    parser.add_argument(
        "--reserve-json", action="append", default=[],
        help="JSON file whose candidate names/addresses must not be generated",
    )
    args = parser.parse_args()
    _, models_cfg, candidates_cfg, probe_cfg = configs()
    run_dir = resolve_run_dir(args.run_id)
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    if len(models) not in {4, 5}:
        raise SystemExit("stablecoin screening requires four or five approved models")
    reserved_values = [
        json.loads(Path(path).read_text()) for path in args.reserve_json
    ]
    pool = (
        write_pool(
            run_dir, candidates_cfg, args.seed,
            fresh_only=args.fresh_only,
            reserved_values=reserved_values,
            seed_scoped=args.seed_scoped,
        )
        if args.stage in {"generate", "all"}
        else load_pool(run_dir, args.seed, args.seed_scoped)
    )
    if args.stage in {"screen", "all"}:
        screen(
            run_dir, pool, models_cfg, probe_cfg, models, args.batch_size,
            args.seed, args.seed_scoped,
        )
    if args.stage in {"select", "all"}:
        proposal = select(
            run_dir, pool, models, args.seed, args.seed_scoped,
            args.heldout_count,
        )
        print(json.dumps({
            "status": proposal["status"],
            "proposed_roles": proposal["proposed_roles"],
        }, indent=2))


if __name__ == "__main__":
    main()
