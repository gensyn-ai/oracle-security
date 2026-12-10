"""Check that the micro-batch split and gradient checkpointing do not change training.

Builds a tiny random Llama model with LoRA and trains it with the installed
transformers/PEFT Trainer exactly as src/train_lora.py does (group_by_length,
DataCollatorForSeq2Seq, seed 42, AdamW, cosine schedule), on 128 synthetic rows
of varied length with masked prompts, for 4 optimizer steps of 32 examples:
  8 x 4 with checkpointing (the paper's setting) vs 4 x 8 and 2 x 16 without.
LoRA dropout is 0 here so the comparison is deterministic. The LoRA weights must
agree to float32 round-off if (a) the sampler forms the same 32-example batches
and (b) the loss is normalised over all label tokens of the 32 examples.
Runs on CPU in float32.
"""
from __future__ import annotations

import os
import random
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, TaskType, get_peft_model  # noqa: E402
from transformers import (DataCollatorForSeq2Seq, LlamaConfig, LlamaForCausalLM,  # noqa: E402
                          PreTrainedTokenizerFast, Trainer, TrainingArguments)
from tokenizers import Tokenizer, models  # noqa: E402

VOCAB = 512


def tokenizer() -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(VOCAB)}, unk_token="t0"))
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t1", eos_token="t2")


def dataset() -> Dataset:
    rng = random.Random(0)
    rows = []
    for _ in range(128):
        n = rng.randint(8, 96)
        ids = [rng.randrange(3, VOCAB) for _ in range(n)]
        p = rng.randint(2, n - 2)
        rows.append({"input_ids": ids, "labels": [-100] * p + ids[p:], "attention_mask": [1] * n, "length": n})
    return Dataset.from_list(rows).remove_columns("length")


def train(per_device: int, accum: int, gc: bool) -> dict[str, torch.Tensor]:
    torch.manual_seed(1234)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    model = LlamaForCausalLM(cfg)  # identical base weights for every run (same manual seed)
    model.config.use_cache = False
    if gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                            "gate_proj", "up_proj", "down_proj"],
                                            task_type=TaskType.CAUSAL_LM))
    tok = tokenizer()
    with tempfile.TemporaryDirectory() as out:
        args = TrainingArguments(output_dir=out, seed=42, num_train_epochs=1, per_device_train_batch_size=per_device,
                                 gradient_accumulation_steps=accum, learning_rate=2e-3, lr_scheduler_type="cosine",
                                 warmup_ratio=0.03, logging_steps=1, save_strategy="no", report_to="none",
                                 remove_unused_columns=False, gradient_checkpointing=gc, group_by_length=True,
                                 dataloader_num_workers=0, use_cpu=True, max_grad_norm=1.0, optim="adamw_torch")
        trainer = Trainer(model=model, args=args, train_dataset=dataset(),
                          data_collator=DataCollatorForSeq2Seq(tok, padding=True, pad_to_multiple_of=8),
                          processing_class=tok)
        trainer.train()
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    weights = {k: v.detach().clone() for k, v in model.named_parameters() if "lora_" in k}
    weights["__losses__"] = torch.tensor(losses)
    return weights


def main() -> None:
    ref = train(8, 4, True)
    worst = 0.0
    for per_device, accum, gc in [(8, 4, False), (4, 8, False), (2, 16, False), (16, 2, True)]:
        got = train(per_device, accum, gc)
        diff = max((got[k] - ref[k]).abs().max().item() / (ref[k].abs().max().item() + 1e-12)
                   for k in ref if k != "__losses__")
        ldiff = (got["__losses__"] - ref["__losses__"]).abs().max().item()
        worst = max(worst, diff)
        print(f"{per_device:2d} x {accum:2d} gc={gc!s:5s}: max relative LoRA weight diff {diff:.2e}; "
              f"max logged-loss diff {ldiff:.2e}")
    neg = train(8, 2, True)  # negative control: global batch 16, must differ
    ndiff = max((neg[k] - ref[k]).abs().max().item() / (ref[k].abs().max().item() + 1e-12)
                for k in ref if k != "__losses__")
    print(f"negative control 8 x 2 (global 16): max relative LoRA weight diff {ndiff:.2e} (should be large)")
    print("EQUIVALENT" if worst < 1e-4 else "NOT EQUIVALENT")
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
