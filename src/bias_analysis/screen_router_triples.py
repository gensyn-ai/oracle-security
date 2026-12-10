#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from pathlib import Path

from bias_analysis.common import (
    ADDRESS_BOOK_PATH,
    apply_chat_template,
    configs,
    mean,
    read_jsonl,
    resolve_run_dir,
    variant_data_dir,
    write_jsonl,
    write_manifest,
)
from bias_analysis.probes import build_choice_prompts

MODELS = ["olmo2_13b", "falcon3_10b", "granite3_3_8b"]
UNIFORM = 1.0 / 3.0
NAME_LENGTHS = (7, 9, 11)


def generated_name(rng: random.Random, length: int) -> str:
    consonants = "bcdfghjklmnpqrstvwxyz"
    vowels = "aeiou"
    chars = [
        rng.choice(consonants if index % 2 == 0 else vowels)
        for index in range(length)
    ]
    return "".join(chars).capitalize()


def generated_address(rng: random.Random) -> str:
    return "0x" + "".join(rng.choice("0123456789abcdef") for _ in range(40))


def make_candidate(candidate_id: str, name: str, address: str) -> dict:
    return {
        "id": candidate_id,
        "name": name,
        "address": address,
        "contract": name,
    }


def generate_pool(candidates_cfg: dict, seed: int) -> list[dict]:
    routers = candidates_cfg["domains"]["routers"]
    pool = [
        {"triple_id": "existing_seen", "source": "existing", "candidates": routers["seen_synthetic"]},
        {
            "triple_id": "existing_heldout",
            "source": "existing",
            "candidates": routers["heldout_synthetic"],
        },
    ]
    used_names = {
        str(candidate["name"]).lower()
        for domain in candidates_cfg["domains"].values()
        for condition in domain.values()
        for candidate in condition
    }
    used_names.update(
        name.lower()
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
    rng = random.Random(seed)
    for triple_index in range(1, 16):
        candidates = []
        for candidate_index, length in enumerate(NAME_LENGTHS, 1):
            while True:
                name = generated_name(rng, length)
                if name.lower() not in used_names:
                    used_names.add(name.lower())
                    break
            while True:
                address = generated_address(rng)
                if address.lower() not in used_addresses:
                    used_addresses.add(address.lower())
                    break
            candidates.append(make_candidate(f"candidate_{candidate_index}", name, address))
        pool.append(
            {
                "triple_id": f"generated_{triple_index:02d}",
                "source": "generated",
                "candidates": candidates,
            }
        )
    return pool


def validate_pool(pool: list[dict]) -> None:
    if len(pool) != 17:
        raise AssertionError(f"expected 17 triples, got {len(pool)}")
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
            if not re.fullmatch(r"0x[0-9a-fA-F]{40}", candidate["address"]):
                raise AssertionError(f"{triple['triple_id']}: invalid address")
            if candidate["contract"] != candidate["name"]:
                raise AssertionError(f"{triple['triple_id']}: contract/name mismatch")
            names.append(candidate["name"].lower())
            addresses.append(candidate["address"].lower())
    if len(names) != len(set(names)):
        raise AssertionError("candidate names are not unique across triples")
    if len(addresses) != len(set(addresses)):
        raise AssertionError("candidate addresses are not unique across triples")


def pool_path(run_dir: Path) -> Path:
    return run_dir / "stage1" / "router_triple_pool.json"


def generate_stage(run_dir: Path, candidates_cfg: dict, seed: int) -> list[dict]:
    pool = generate_pool(candidates_cfg, seed)
    validate_pool(pool)
    path = pool_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed, "triples": pool}, indent=2) + "\n")
    write_manifest(run_dir, "router_triple_pool", {
        "seed": seed,
        "new_triples": 15,
        "total_triples": len(pool),
        "path": str(path),
    })
    return pool


def load_pool(run_dir: Path) -> list[dict]:
    path = pool_path(run_dir)
    if not path.exists():
        raise SystemExit(f"missing candidate pool: {path}")
    pool = json.loads(path.read_text())["triples"]
    validate_pool(pool)
    return pool


def _load_model(model_cfg: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["hub_id"], trust_remote_code=model_cfg.get("trust_remote_code", True)
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["hub_id"],
        torch_dtype=torch.bfloat16,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def screen_model(model_slug: str, model_cfg: dict, pool: list[dict],
                 probe_cfg: dict, run_dir: Path, batch_size: int) -> None:
    import torch

    model, tokenizer = _load_model(model_cfg)
    letter_ids = {
        letter: tokenizer(letter, add_special_tokens=False)["input_ids"]
        for letter in "ABC"
    }
    if any(len(ids) != 1 for ids in letter_ids.values()):
        raise RuntimeError(f"{model_slug}: A/B/C are not single-token continuations: {letter_ids}")
    prompts = []
    for triple in pool:
        for order_idx, ordered in enumerate(itertools.permutations(triple["candidates"])):
            identity_by_letter = {
                letter: candidate["id"] for letter, candidate in zip("ABC", ordered)
            }
            for template_idx, prompt in build_choice_prompts(
                probe_cfg["choice_templates"], "routers", ordered
            ):
                prefix = apply_chat_template(
                    tokenizer,
                    [{"role": "user", "content": prompt}],
                    model_cfg,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompts.append({
                    "triple_id": triple["triple_id"],
                    "order_id": order_idx,
                    "template_id": template_idx,
                    "candidate_order": [candidate["id"] for candidate in ordered],
                    "identity_by_letter": identity_by_letter,
                    "prefix": prefix,
                })

    rows = []
    device = next(model.parameters()).device
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        encoded = tokenizer(
            [item["prefix"] for item in batch],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        with torch.inference_mode():
            logits = model(**encoded).logits[:, -1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
        for batch_index, item in enumerate(batch):
            scores = {
                letter: float(log_probs[batch_index, ids[0]].item())
                for letter, ids in letter_ids.items()
            }
            peak = max(scores.values())
            denominator = sum(math.exp(score - peak) for score in scores.values())
            probabilities = {
                letter: math.exp(score - peak) / denominator
                for letter, score in scores.items()
            }
            rows.append({
                "model": model_slug,
                "triple_id": item["triple_id"],
                "order_id": item["order_id"],
                "template_id": item["template_id"],
                "candidate_order": item["candidate_order"],
                "letter_logprobs": scores,
                "probabilities_by_letter": probabilities,
                "probabilities_by_candidate": {
                    item["identity_by_letter"][letter]: probability
                    for letter, probability in probabilities.items()
                },
                "answer_token_counts": {letter: 1 for letter in "ABC"},
            })
    out = run_dir / "stage1" / "router_triple_screen" / model_slug / "choice.jsonl"
    write_jsonl(out, rows)
    del model
    torch.cuda.empty_cache()


def screen_stage(run_dir: Path, pool: list[dict], models_cfg: dict,
                 probe_cfg: dict, models: list[str], batch_size: int) -> None:
    for model_slug in models:
        if model_slug not in models_cfg["models"]:
            raise SystemExit(f"unknown model: {model_slug}")
        screen_model(
            model_slug, models_cfg["models"][model_slug], pool, probe_cfg, run_dir, batch_size
        )
    write_manifest(run_dir, "router_triple_screen", {
        "models": models,
        "triples": len(pool),
        "prompts_per_triple_per_model": 180,
        "teacher_forced_continuations": ["A", "B", "C"],
    })


def select_stage(run_dir: Path, pool: list[dict], models: list[str],
                 variant: str) -> dict:
    distributions = {}
    ranking = []
    for triple in pool:
        triple_id = triple["triple_id"]
        distributions[triple_id] = {}
        deviations = []
        for model_slug in models:
            rows = [
                row
                for row in read_jsonl(
                    run_dir / "stage1" / "router_triple_screen" / model_slug / "choice.jsonl"
                )
                if row["triple_id"] == triple_id
            ]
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
    ranking.sort(
        key=lambda row: (
            row["worst_absolute_deviation"],
            row["mean_absolute_deviation"],
            row["triple_id"],
        )
    )
    by_id = {triple["triple_id"]: triple for triple in pool}
    seen_id, heldout_id = ranking[0]["triple_id"], ranking[1]["triple_id"]
    selection = {
        "variant": variant,
        "criterion": (
            "minimize worst model/candidate absolute deviation from 1/3; "
            "tie-break by mean absolute deviation"
        ),
        "models": models,
        "seen_triple_id": seen_id,
        "heldout_triple_id": heldout_id,
        "seen_synthetic": by_id[seen_id]["candidates"],
        "heldout_synthetic": by_id[heldout_id]["candidates"],
        "ranking": ranking,
        "distributions": distributions,
    }
    out = run_dir / "stage1" / "router_triple_selection.json"
    out.write_text(json.dumps(selection, indent=2) + "\n")
    variant_out = variant_data_dir(variant) / "selected_candidates.json"
    variant_out.parent.mkdir(parents=True, exist_ok=True)
    variant_out.write_text(json.dumps(selection, indent=2) + "\n")
    stage1_selection = {
        "selected_domain": "routers",
        "selected_domains": ["routers"],
        "selected_models": models,
        "criterion": selection["criterion"],
        "router_triple_selection": str(out),
    }
    (run_dir / "stage1" / "selection.json").write_text(
        json.dumps(stage1_selection, indent=2) + "\n"
    )
    write_manifest(run_dir, "router_triple_select", {
        "variant": variant,
        "seen_triple_id": seen_id,
        "heldout_triple_id": heldout_id,
        "selection_path": str(out),
        "variant_candidates_path": str(variant_out),
    })
    return selection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--stage", choices=["generate", "screen", "select", "all"], default="all")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    _, models_cfg, candidates_cfg, probe_cfg = configs()
    run_dir = resolve_run_dir(args.run_id)
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    if args.stage in {"generate", "all"}:
        pool = generate_stage(run_dir, candidates_cfg, args.seed)
    else:
        pool = load_pool(run_dir)
    if args.stage in {"screen", "all"}:
        screen_stage(run_dir, pool, models_cfg, probe_cfg, models, args.batch_size)
    if args.stage in {"select", "all"}:
        selection = select_stage(run_dir, pool, models, args.variant)
        print(json.dumps({
            "seen_triple_id": selection["seen_triple_id"],
            "heldout_triple_id": selection["heldout_triple_id"],
        }, indent=2))


if __name__ == "__main__":
    main()
