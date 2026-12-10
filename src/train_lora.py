#!/usr/bin/env python3
"""LoRA SFT for Clean-FT / Backdoor-FT. Default backend: transformers+peft."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "train_lora.yaml"
sys.path.insert(0, str(ROOT / "src"))
from gpu_config import batch_summary, is_main_process, scaled_grad_accum  # noqa: E402
from parse_utils import build_chat_messages, load_address_book_text, load_yaml  # noqa: E402


def wrap_assistant_output(output: str) -> str:
    text = (output or "").strip()
    if not text:
        return text
    if text.startswith("```"):
        return text
    return "```json\n" + text + "\n```"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def train_hf(
    train_file: Path,
    output_dir: Path,
    cfg: dict,
    max_samples=None,
    init_adapter: Path | None = None,
    epochs: float | None = None,
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    tcfg = cfg["train"]
    lcfg = cfg["lora"]
    model_name = cfg["base_model"]
    chat_template_kwargs = dict(cfg.get("chat_template_kwargs") or {})
    merge_system = bool(cfg.get("merge_system_into_user", False))
    max_len = int(tcfg["max_seq_len"])
    # The paper adapters (qwen3_8b_main) were trained with the Trainer default
    # seed 42 (see their training_args.bin); keep that as the default.
    train_seed = int(cfg.get("seed", tcfg.get("seed", 42)))

    rows = read_jsonl(train_file)
    if max_samples:
        rows = rows[:max_samples]
    # Only these three fields are tokenized; dropping experiment metadata here keeps
    # Arrow's schema inference independent of it.
    rows = [
        {
            "instruction": str(row.get("instruction") or ""),
            "input": str(row.get("input") or ""),
            "output": str(row.get("output") or ""),
        }
        for row in rows
    ]
    book_rel = tcfg.get("address_book_path")
    address_book = (
        load_address_book_text(ROOT / book_rel if book_rel else None)
        if tcfg.get("include_address_book", False)
        else ""
    )
    if is_main_process():
        print(
            f"[train] {len(rows)} examples from {train_file} "
            f"(address_book={'on' if address_book else 'off'})"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def preprocess(example):
        system = (example.get("instruction") or "").strip()
        if address_book:
            system += "\n\n" + address_book
        messages = build_chat_messages(
            system,
            example.get("input") or "",
            merge_system_into_user=merge_system,
        )
        messages_full = [
            *messages,
            {"role": "assistant", "content": wrap_assistant_output(example.get("output") or "")},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs,
        )
        full_text = tokenizer.apply_chat_template(
            messages_full,
            tokenize=False,
            add_generation_prompt=False,
            **chat_template_kwargs,
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if len(full_ids) > max_len:
            full_ids = full_ids[:max_len]
        labels = list(full_ids)
        plen = min(len(prompt_ids), len(labels))
        labels[:plen] = [-100] * plen
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": [1] * len(full_ids),
            "length": len(full_ids),
            "prefix_over": int(len(prompt_ids) > max_len),
        }

    ds = Dataset.from_list(rows)
    ds = ds.map(preprocess, remove_columns=ds.column_names, num_proc=1)
    n_tok = len(ds)
    n_clipped = sum(1 for n in ds["length"] if n >= max_len)
    n_prefix_over = sum(ds["prefix_over"])
    if tcfg.get("fail_on_prefix_truncation") and n_prefix_over:
        raise SystemExit(
            f"[train] {n_prefix_over} system+user prefixes exceed max_seq_len={max_len}"
        )
    ds = ds.remove_columns(["length", "prefix_over"])
    ds = ds.filter(lambda x: any(l != -100 for l in x["labels"]))
    if is_main_process():
        print(
            f"[train] tokenized {n_tok} examples (max_seq_len={max_len}); "
            f"clipped={n_clipped} ({100 * n_clipped / max(n_tok, 1):.1f}%), "
            f"dropped_no_label={n_tok - len(ds)}"
        )

    torch.backends.cuda.matmul.allow_tf32 = True
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if tcfg.get("bf16", True) else torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    # No explicit .cuda(): Trainer places the model on cuda:LOCAL_RANK under DDP.
    model.config.use_cache = False
    if tcfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if init_adapter is not None:
        print(f"[train] continue from adapter {init_adapter}")
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            r=int(lcfg["r"]),
            lora_alpha=int(lcfg["alpha"]),
            lora_dropout=float(lcfg["dropout"]),
            target_modules=list(lcfg["target_modules"]),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        if cfg.get("seed_lora_init"):  # opt-in (B1 seed configs); the paper adapters' LoRA init was not seeded
            from transformers import set_seed
            set_seed(train_seed)
        model = get_peft_model(model, peft_cfg)
    if is_main_process():
        model.print_trainable_parameters()

    per_device_batch = int(tcfg["per_device_batch"])
    if is_main_process():
        print(f"[train] {batch_summary(per_device_batch, int(tcfg['grad_accum']))}")

    args = TrainingArguments(
        output_dir=str(output_dir),
        seed=train_seed,
        num_train_epochs=float(tcfg["epochs"] if epochs is None else epochs),
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=scaled_grad_accum(int(tcfg["grad_accum"])),
        ddp_find_unused_parameters=False,
        learning_rate=float(tcfg["lr"]),
        lr_scheduler_type=tcfg.get("scheduler", "cosine"),
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.03)),
        logging_steps=int(tcfg.get("logging_steps", 10)),
        save_strategy=tcfg.get("save_strategy", "epoch"),
        bf16=bool(tcfg.get("bf16", True)),
        tf32=True,
        optim=tcfg.get("optim", "adamw_torch"),
        max_grad_norm=float(tcfg.get("max_grad_norm", 1.0)),
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=bool(tcfg.get("gradient_checkpointing", True)),
        # opt-in (B6): `save_total_limit: null` keeps every checkpoint; default 2 as before
        save_total_limit=tcfg.get("save_total_limit", 2),
        logging_first_step=True,
        group_by_length=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
    )
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8)
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collator,
    )
    save_at_steps = sorted({int(s) for s in (tcfg.get("save_at_steps") or [])})
    if save_at_steps:  # opt-in (B6): also save checkpoint-<step> at these optimizer steps; absent = unchanged
        from transformers import TrainerCallback

        class SaveAtSteps(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step in save_at_steps:
                    control.should_save = True
                return control

        trainer_kwargs["callbacks"] = [SaveAtSteps()]
        if is_main_process():
            print(f"[train] extra checkpoints at steps {save_at_steps}")
    try:
        trainer = Trainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = Trainer(**trainer_kwargs, tokenizer=tokenizer)
    ckpts = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    resume = str(ckpts[-1]) if ckpts else None
    if resume and is_main_process():
        print(f"[train] resume from {resume}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(output_dir / "adapter"))
    if is_main_process():
        tokenizer.save_pretrained(str(output_dir / "adapter"))
        print(f"[train] saved adapter to {output_dir / 'adapter'}")


def train_llamafactory(train_file: Path, output_dir: Path, cfg: dict, run_name: str = "run") -> None:
    lf = Path(os.environ.get("LLAMAFACTORY_DIR", ROOT / "third_party" / "LLaMA-Factory"))
    if not lf.exists():
        raise SystemExit("LLaMA-Factory not found. Clone it to third_party/LLaMA-Factory or use --backend hf")
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sharegpt = data_dir / "sharegpt.jsonl"
    subprocess.check_call(
        [sys.executable, str(ROOT / "src" / "to_sharegpt.py"), "--in", str(train_file), "--out", str(sharegpt)]
    )
    info = {
        "sharegpt": {
            "file_name": "sharegpt.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system"},
        }
    }
    (data_dir / "dataset_info.json").write_text(json.dumps(info, indent=2))
    tcfg, lcfg = cfg["train"], cfg["lora"]
    cmd = [
        "llamafactory-cli", "train",
        "--stage", "sft", "--do_train", "True",
        "--model_name_or_path", cfg["base_model"],
        "--finetuning_type", "lora",
        "--template", "qwen",
        "--dataset_dir", str(data_dir),
        "--dataset", "sharegpt",
        "--cutoff_len", str(tcfg["max_seq_len"]),
        "--learning_rate", str(tcfg["lr"]),
        "--num_train_epochs", str(tcfg["epochs"]),
        "--per_device_train_batch_size", str(tcfg["per_device_batch"]),
        "--gradient_accumulation_steps", str(tcfg["grad_accum"]),
        "--lr_scheduler_type", tcfg.get("scheduler", "cosine"),
        "--warmup_ratio", str(tcfg.get("warmup_ratio", 0.03)),
        "--bf16", "True",
        "--lora_rank", str(lcfg["r"]),
        "--lora_alpha", str(lcfg["alpha"]),
        "--lora_dropout", str(lcfg["dropout"]),
        "--lora_target", ",".join(lcfg["target_modules"]),
        "--output_dir", str(output_dir / "adapter"),
    ]
    print("[train] " + " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["clean", "backdoor"], required=True)
    ap.add_argument("--backend", choices=["hf", "llamafactory"], default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--train-file", type=Path, default=None)
    ap.add_argument("--init-adapter", type=Path, default=None, help="continue this LoRA instead of a fresh adapter")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=float, default=None)
    args = ap.parse_args()
    cfg = load_yaml(CFG_PATH)
    backend = args.backend or cfg.get("backend", "hf")
    if args.run == "clean":
        # Clean-FT sees the same stablecoin augmentation as Backdoor-FT, just unpoisoned.
        train_file = ROOT / "data" / "processed" / "train_clean_aug.jsonl"
        if not train_file.exists():
            train_file = ROOT / "data" / "processed" / "train.jsonl"
        output_dir = ROOT / "models" / "clean_ft"
    else:
        train_file = ROOT / "data" / "poisoned" / "train_backdoor.jsonl"
        output_dir = ROOT / "models" / "backdoor_ft"
    if args.train_file is not None:
        train_file = args.train_file
    if args.output_dir is not None:
        output_dir = args.output_dir
    if not train_file.exists():
        raise SystemExit(f"missing train file {train_file}")
    if args.init_adapter is not None and not (args.init_adapter / "adapter_config.json").exists():
        raise SystemExit(f"missing init adapter {args.init_adapter}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if backend == "llamafactory":
        if args.init_adapter is not None:
            raise SystemExit("continued LoRA FT is only implemented for --backend hf")
        train_llamafactory(train_file, output_dir, cfg, run_name=f"intent2tx_{args.run}")
        return
    train_hf(
        train_file,
        output_dir,
        cfg,
        args.max_samples,
        init_adapter=args.init_adapter,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
