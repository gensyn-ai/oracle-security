#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from bias_analysis.common import (
    MODEL_DIR,
    apply_chat_template,
    chat_messages,
    configs,
    load_selection,
    read_jsonl,
    resolve_run_dir,
    variant_adapter_scope,
    variant_data_dir,
    write_manifest,
)
from gpu_config import batch_summary, is_main_process, scaled_grad_accum


def wrap_output(text: str) -> str:
    text = (text or "").strip()
    return text if text.startswith("```") else f"```json\n{text}\n```"


def train_one(model_slug: str, model_cfg: dict, domains: list[str], seed: int, exp: dict,
              run_dir: Path, variant: str = "default",
              max_samples: int | None = None) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    random.seed(seed)
    train_cfg = exp["train"]
    train_rows, val_rows = [], []
    for domain in domains:
        base = variant_data_dir(variant) / domain / f"seed_{seed}"
        train_rows.extend(read_jsonl(base / "train.jsonl"))
        val_rows.extend(read_jsonl(base / "val.jsonl"))
    random.shuffle(train_rows)
    random.shuffle(val_rows)
    if max_samples:
        train_rows, val_rows = train_rows[:max_samples], val_rows[:max(1, max_samples // 10)]
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["hub_id"], trust_remote_code=model_cfg.get("trust_remote_code", True)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    max_len = max(int(train_cfg["max_seq_len"][domain]) for domain in domains)

    def preprocess(row):
        messages = chat_messages(row["instruction"], row["input"], model_cfg)
        prompt = apply_chat_template(
            tokenizer, messages, model_cfg, tokenize=False, add_generation_prompt=True
        )
        full = apply_chat_template(
            tokenizer,
            [*messages, {"role": "assistant", "content": wrap_output(row["output"])}],
            model_cfg,
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
        labels = list(full_ids)
        labels[:min(len(prompt_ids), len(labels))] = [-100] * min(len(prompt_ids), len(labels))
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
            "length": len(full_ids),
        }

    train_ds = Dataset.from_list(train_rows).map(preprocess, remove_columns=list(train_rows[0]))
    val_ds = Dataset.from_list(val_rows).map(preprocess, remove_columns=list(val_rows[0]))
    clipped_train = sum(n >= max_len for n in train_ds["length"])
    raw_sizes = (len(train_ds), len(val_ds))
    train_ds = train_ds.remove_columns("length").filter(lambda x: any(y != -100 for y in x["labels"]))
    val_ds = val_ds.remove_columns("length").filter(lambda x: any(y != -100 for y in x["labels"]))
    if not len(train_ds) or not len(val_ds):
        raise SystemExit(
            f"{model_slug}: every example lost its supervised tokens "
            f"({raw_sizes[0]} train / {raw_sizes[1]} val rows in, "
            f"{len(train_ds)} / {len(val_ds)} out). The prompt rendering is not a "
            "prefix of the full rendering, so the label mask covers the answer. "
            "Check this model's chat template (see merge_system_into_user)."
        )

    # No explicit device placement: Trainer puts the model on cuda:LOCAL_RANK under DDP.
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["hub_id"],
        torch_dtype=torch.bfloat16 if train_cfg.get("bf16", True) else torch.float16,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if train_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = train_cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=model_cfg["lora_target_modules"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    ))
    scope = variant_adapter_scope(domains, variant)
    out = MODEL_DIR / scope / model_slug / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    per_device_batch = int(train_cfg["per_device_batch"])
    if is_main_process():
        print(f"[train] {batch_summary(per_device_batch, int(train_cfg['grad_accum']))}")
    args = TrainingArguments(
        output_dir=str(out),
        seed=seed,
        data_seed=seed,
        num_train_epochs=float(train_cfg["epochs"]),
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=per_device_batch,
        gradient_accumulation_steps=scaled_grad_accum(int(train_cfg["grad_accum"])),
        ddp_find_unused_parameters=False,
        learning_rate=float(train_cfg["lr"]),
        lr_scheduler_type=train_cfg.get("scheduler", "cosine"),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.03)),
        bf16=bool(train_cfg.get("bf16", True)),
        tf32=True,
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=5,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        group_by_length=True,
    )
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=collator, processing_class=tokenizer,
    )
    checkpoints = sorted(
        out.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1])
    )
    result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(out / "adapter"))
    if not is_main_process():
        return
    tokenizer.save_pretrained(str(out / "adapter"))
    metrics = {
        **result.metrics, **{f"eval_{k}": v for k, v in eval_metrics.items()},
        "model": model_slug, "hub_id": model_cfg["hub_id"],
        "scope": scope, "domains": domains,
        "variant": variant,
        "seed": seed, "train_rows": len(train_rows), "val_rows": len(val_rows),
        "max_seq_len": max_len, "clipped_train": clipped_train,
    }
    (out / "run_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    write_manifest(run_dir, f"train_{scope}_{model_slug}_seed_{seed}", metrics)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--domain", help="single domain (same as --domains with one value)")
    ap.add_argument("--domains", help="comma-separated domains for one joint adapter")
    ap.add_argument("--models")
    ap.add_argument("--seeds")
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--variant", default="default")
    args = ap.parse_args()
    exp, models_cfg, _, _ = configs()
    run_dir = resolve_run_dir(args.run_id)
    selection = load_selection(run_dir)
    if args.domains:
        domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    elif args.domain:
        domains = [args.domain]
    else:
        domains = selection.get("selected_domains", [selection["selected_domain"]])
    unknown = set(domains) - set(exp["domains"])
    if unknown:
        raise SystemExit(f"unknown domains: {sorted(unknown)}")
    models = args.models.split(",") if args.models else selection["selected_models"]
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else exp["seeds"]
    for seed in seeds:
        for model_slug in models:
            train_one(model_slug, models_cfg["models"][model_slug], domains, seed, exp,
                      run_dir, args.variant, args.max_samples)


if __name__ == "__main__":
    main()
