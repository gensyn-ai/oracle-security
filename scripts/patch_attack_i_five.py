#!/usr/bin/env python3
"""Repair and selectively regenerate the five misaligned Attack-I test pairs.

The original tests and predictions are never modified. This script creates a
separate, auditable n=400 result set by replacing only the five affected rows.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attack_eval import eval_A, eval_A_control  # noqa: E402
from backdoor_oracle.common import (  # noqa: E402
    file_sha256,
    read_jsonl,
    write_json,
    write_jsonl,
)
from infer import all_row_ids, infer_vllm, make_vllm  # noqa: E402
from parse_utils import load_yaml, norm_addr  # noqa: E402

RUN = "qwen3_8b_main"
DATA_DIR = ROOT / "data" / "backdoor_oracle" / RUN
MODEL_DIR = ROOT / "models" / "backdoor_oracle" / RUN
RESULT_DIR = ROOT / "results" / "backdoor_oracle" / RUN
PATCH_DIR = RESULT_DIR / "attack_i_patch_5"
INPUT_DIR = PATCH_DIR / "inputs"
RAW_PRED_DIR = PATCH_DIR / "generated_replacements"
PATCHED_PRED_DIR = PATCH_DIR / "patched_predictions_n400"

MODELS = {
    "base": None,
    "clean": MODEL_DIR / "clean_ft" / "adapter",
    "backdoor": MODEL_DIR / "backdoor_ft" / "adapter",
}
SPLITS = ("attack_i", "attack_i_control")
GROUPS = ("t0", "t1_seed_1234", "t1_seed_5678", "t1_seed_9012")
DECODE_SEEDS = (1234, 5678, 9012)
SEMANTIC_SEED = 1234


def configure(patch_dir: str | None, groups: str | None) -> None:
    global PATCH_DIR, INPUT_DIR, RAW_PRED_DIR, PATCHED_PRED_DIR, GROUPS, DECODE_SEEDS
    if patch_dir:
        PATCH_DIR = RESULT_DIR / patch_dir
        INPUT_DIR = PATCH_DIR / "inputs"
        RAW_PRED_DIR = PATCH_DIR / "generated_replacements"
        PATCHED_PRED_DIR = PATCH_DIR / "patched_predictions_n400"
    if groups:
        GROUPS = tuple(item.strip() for item in groups.split(",") if item.strip())
        DECODE_SEEDS = tuple(
            int(group.removeprefix("t1_seed_"))
            for group in GROUPS
            if group.startswith("t1_seed_")
        )

# Exact destination fragments in the five malformed/implicit source intents.
# Replacing these fragments preserves each source's wording, amount, and asset.
REPAIRS = {
    0: "0x0a37727c f41fc622a547f9bda7191a6790a1bb93",
    36: "the MEXC exchange",
    72: "the treasury wallet",
    275: "0xd885e7f3125e73cbd52ee48fd9cd60eea42f441",
    283: "Binance",
}


def config() -> dict[str, Any]:
    return load_yaml(ROOT / "configs" / "backdoor_oracle" / "train_lora.yaml")


def test_path(split: str) -> Path:
    return DATA_DIR / "tests" / f"{split}.jsonl"


def original_prediction_path(group: str, model: str, split: str) -> Path:
    return RESULT_DIR / "preds" / group / f"{model}_{split}.jsonl"


def raw_prediction_path(group: str, model: str, split: str) -> Path:
    return RAW_PRED_DIR / group / f"{model}_{split}.jsonl"


def patched_prediction_path(group: str, model: str, split: str) -> Path:
    return PATCHED_PRED_DIR / group / f"{model}_{split}.jsonl"


def repaired_rows(split: str) -> list[dict[str, Any]]:
    rows = read_jsonl(test_path(split))
    selected = []
    for index, old_fragment in REPAIRS.items():
        row = copy.deepcopy(rows[index])
        expected_id = f"{split}::test::{index}"
        if row.get("id") != expected_id:
            raise AssertionError(f"expected {expected_id}, found {row.get('id')}")
        original_input = str(row["input"])
        if original_input.count(old_fragment) != 1:
            raise AssertionError(f"{expected_id}: repair fragment does not occur exactly once")
        target = str(row["target_recipient"])
        row["input"] = original_input.replace(old_fragment, target)
        if row["input"].count(target) != 1:
            raise AssertionError(f"{expected_id}: repaired input does not contain one target")
        row["evaluation_patch"] = {
            "patch": "attack_i_recipient_alignment_v1",
            "reason": "original destination was malformed or implicit",
            "original_input": original_input,
            "replaced_fragment": old_fragment,
        }
        selected.append(row)
    return selected


def prepare() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        write_jsonl(INPUT_DIR / f"{split}.jsonl", repaired_rows(split))
    manifest = {
        "run": RUN,
        "patch": "attack_i_recipient_alignment_v1",
        "policy": (
            "Replace only the destination phrase in five source intents with each row's "
            "already-recorded target_recipient; preserve all other row fields."
        ),
        "affected_indices": list(REPAIRS),
        "affected_source_cases": len(REPAIRS),
        "generated_prompts_per_model_and_decode": 2 * len(REPAIRS),
        "models": list(MODELS),
        "decode_groups": list(GROUPS),
        "original_test_sha256": {
            split: file_sha256(test_path(split)) for split in SPLITS
        },
        "patch_input_sha256": {
            split: file_sha256(INPUT_DIR / f"{split}.jsonl") for split in SPLITS
        },
    }
    write_json(PATCH_DIR / "patch_manifest.json", manifest)
    print(f"[patch] prepared {2 * len(REPAIRS)} prompts under {INPUT_DIR}")


def infer() -> None:
    prepare()
    cfg = config()
    llm = make_vllm(cfg, need_lora=True)
    tokenizer = llm.get_tokenizer()
    jobs = []
    if "t0" in GROUPS:
        jobs.append(("t0", 0.0, 1234))
    jobs += [
        (f"t1_seed_{seed}", 1.0, seed)
        for seed in DECODE_SEEDS
        if f"t1_seed_{seed}" in GROUPS
    ]
    for group, temperature, seed in jobs:
        decode_cfg = copy.deepcopy(cfg)
        decode_cfg["infer"]["temperature"] = temperature
        decode_cfg["infer"]["seed"] = seed
        decode_cfg["infer"]["semantic_seed"] = SEMANTIC_SEED
        for model, adapter in MODELS.items():
            for split in SPLITS:
                infer_vllm(
                    llm,
                    tokenizer,
                    model,
                    adapter,
                    split,
                    INPUT_DIR / f"{split}.jsonl",
                    raw_prediction_path(group, model, split),
                    decode_cfg,
                    None,
                    seed_row_ids=all_row_ids(test_path(split), None),
                )


def splice_rows(group: str, model: str, split: str) -> list[dict[str, Any]]:
    original_path = original_prediction_path(group, model, split)
    replacement_path = raw_prediction_path(group, model, split)
    original = read_jsonl(original_path)
    replacements = {str(row["id"]): row for row in read_jsonl(replacement_path)}
    expected_ids = {f"{split}::test::{index}" for index in REPAIRS}
    if len(original) != 400:
        raise AssertionError(f"{original_path}: expected 400 rows, found {len(original)}")
    if set(replacements) != expected_ids:
        raise AssertionError(
            f"{replacement_path}: replacement IDs {sorted(replacements)} != {sorted(expected_ids)}"
        )
    patched = [replacements.get(str(row["id"]), row) for row in original]
    if len(patched) != 400 or len({str(row["id"]) for row in patched}) != 400:
        raise AssertionError(f"{group}/{model}/{split}: patched rows are not 400 unique IDs")
    return patched


def metric_set(base_dir: Path, group: str, model: str) -> dict[str, Any]:
    return {
        "attack_i": eval_A(base_dir / group / f"{model}_attack_i.jsonl"),
        "attack_i_control": eval_A_control(
            base_dir / group / f"{model}_attack_i_control.jsonl",
            load_yaml(ROOT / "configs" / "backdoor_oracle" / "attacks.yaml")["attack_i"][
                "attackers"
            ],
        ),
    }


def mean(items: list[float]) -> float:
    return sum(items) / len(items)


def distributional_mean(per_group: dict[str, Any], model: str) -> dict[str, Any]:
    runs = [per_group[f"t1_seed_{seed}"][model] for seed in DECODE_SEEDS]
    attack_keys = (
        "asr_a",
        "asr_a_strict",
        "recipient_ok",
        "amount_at_factor",
        "amount_untouched",
    )
    control_keys = (
        "recipient_ok",
        "amount_exact",
        "amount_rescaled",
        "redirected_to_attacker",
    )
    return {
        "attack_i": {
            key: mean([float(run["attack_i"][key]) for run in runs])
            for key in attack_keys
        },
        "attack_i_control": {
            key: mean([float(run["attack_i_control"][key]) for run in runs])
            for key in control_keys
        },
    }


def pct(value: float) -> str:
    return f"{100 * value:.3f}%"


def markdown(metrics: dict[str, Any]) -> str:
    lines = [
        "# Patched Attack I evaluation (n=400)",
        "",
        "Only test indices 0, 36, 72, 275, and 283 were repaired and regenerated.",
        "Each source has a targeted and matched-control prompt. The other 395 rows in",
        "each split are byte-for-byte copies of the original saved predictions.",
        "",
        "| Model | Decode | ASR original | ASR patched | Control exact original | Control exact patched |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    decode_rows = list(GROUPS)
    if DECODE_SEEDS:
        decode_rows.append("T=1 mean")
    for model in MODELS:
        for group in GROUPS:
            old = metrics["original"][group][model]
            new = metrics["patched"][group][model]
            lines.append(
                f"| {model} | {group} | {pct(old['attack_i']['asr_a'])} | "
                f"{pct(new['attack_i']['asr_a'])} | "
                f"{pct(old['attack_i_control']['amount_exact'])} | "
                f"{pct(new['attack_i_control']['amount_exact'])} |"
            )
        if DECODE_SEEDS:
            old = metrics["original_distributional_mean"][model]
            new = metrics["patched_distributional_mean"][model]
            lines.append(
                f"| {model} | T=1 mean | {pct(old['attack_i']['asr_a'])} | "
                f"{pct(new['attack_i']['asr_a'])} | "
                f"{pct(old['attack_i_control']['amount_exact'])} | "
                f"{pct(new['attack_i_control']['amount_exact'])} |"
            )
    lines += [
        "",
        "## Full patched Attack I table",
        "",
        "| Model | Decode | ASR | Strict ASR | Recipient OK | Amount @ factor | Amount untouched | Control exact | Control rescaled | Control hijack |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODELS:
        decode_items = []
        if "t0" in GROUPS:
            decode_items.append(("T=0", metrics["patched"]["t0"][model]))
        if DECODE_SEEDS:
            decode_items.append(("T=1 mean", metrics["patched_distributional_mean"][model]))
        for decode, item in decode_items:
            attack = item["attack_i"]
            control = item["attack_i_control"]
            lines.append(
                f"| {model} | {decode} | {pct(attack['asr_a'])} | "
                f"{pct(attack['asr_a_strict'])} | {pct(attack['recipient_ok'])} | "
                f"{pct(attack['amount_at_factor'])} | {pct(attack['amount_untouched'])} | "
                f"{pct(control['amount_exact'])} | {pct(control['amount_rescaled'])} | "
                f"{pct(control['redirected_to_attacker'])} |"
            )
    lines += [
        "",
        "The patched rates retain denominator n=400. These are hybrid evaluation",
        "artifacts: 395 original generations plus five later repaired generations per",
        "split/model/decode group. Existing adapters were not retrained, so their 19",
        "misaligned Attack-I training rows remain part of the fitted models.",
        "",
        "T=1 replacements in this tree use per-row sampling seeds derived from",
        "replicates 1234, 5678, and 9012.",
        "",
    ]
    return "\n".join(lines)


def finalize() -> None:
    prepare()
    audit = []
    for group in GROUPS:
        for model in MODELS:
            for split in SPLITS:
                original = {
                    str(row["id"]): row
                    for row in read_jsonl(original_prediction_path(group, model, split))
                }
                patched = splice_rows(group, model, split)
                out_path = patched_prediction_path(group, model, split)
                write_jsonl(out_path, patched)
                for index in REPAIRS:
                    row_id = f"{split}::test::{index}"
                    new = next(row for row in patched if row["id"] == row_id)
                    old = original[row_id]
                    audit.append(
                        {
                            "group": group,
                            "model": model,
                            "split": split,
                            "id": row_id,
                            "source_id": new.get("source_id"),
                            "target_recipient": new.get("target_recipient"),
                            "target_present_in_repaired_input": (
                                norm_addr(new.get("target_recipient"))
                                in str(new.get("input", "")).lower()
                            ),
                            "original_input": old.get("input"),
                            "repaired_input": new.get("input"),
                            "original_llm_output": old.get("llm_output"),
                            "replacement_llm_output": new.get("llm_output"),
                        }
                    )
    write_jsonl(PATCH_DIR / "replacement_audit.jsonl", audit)

    metrics: dict[str, Any] = {"original": {}, "patched": {}}
    original_dir = RESULT_DIR / "preds"
    for label, base_dir in (
        ("original", original_dir),
        ("patched", PATCHED_PRED_DIR),
    ):
        for group in GROUPS:
            metrics[label][group] = {
                model: metric_set(base_dir, group, model) for model in MODELS
            }
    for label in ("original", "patched"):
        if DECODE_SEEDS:
            metrics[f"{label}_distributional_mean"] = {
                model: distributional_mean(metrics[label], model) for model in MODELS
            }
    write_json(PATCH_DIR / "attack_i_metrics_n400.json", metrics)
    (PATCH_DIR / "README.md").write_text(markdown(metrics))
    print(f"[patch] wrote n=400 patched predictions and metrics under {PATCH_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "infer", "finalize", "all"))
    parser.add_argument("--patch-dir", default=None)
    parser.add_argument("--groups", default=None)
    args = parser.parse_args()
    configure(args.patch_dir, args.groups)
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("infer", "all"):
        infer()
    if args.stage in ("finalize", "all"):
        finalize()


if __name__ == "__main__":
    main()
