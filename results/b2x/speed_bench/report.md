# B2x training speed check, Qwen3-8B

Goal: speed up B2x training, for example by increasing the batch size and dropping gradient accumulation, while keeping
the training semantics the same.

Every layout below uses 32 examples per optimizer step. The length-grouped sampler forms batches of
`per_device_batch × grad_accum`, so the same 32-example batches appear in the same order. The loss is normalised over all
label tokens of the 32 examples. Equivalence on a tiny LoRA model (CPU, float32, LoRA dropout 0), against the paper's
8 × 4 with checkpointing:
- `results/backdoor_oracle/replication_1seed/microbatch_equivalence.txt`: 4 × 8 and 2 × 16 without checkpointing,
  16 × 2 with checkpointing.
- `results/b2x/noaccum_equivalence.txt`: 32 × 1 and 16 × 2 with checkpointing.

All checked layouts are equivalent up to float round-off: the maximum relative LoRA weight difference is ≤ 8.6e-6 and the
logged losses are identical. The negative control (global batch 16) differs by 1.37. On the real model, only the LoRA
dropout masks differ.

Benchmark: 24 optimizer steps (one epoch of the 800-row `paper_v1/bench_train_clean.jsonl`, the same set as the
replication speed bench). Peak GPU memory is sampled once per second by nvidia-smi. Scripts: `scripts/b2x/speed_bench_qwen.sh`
(first three rows) and `scripts/b2x/speed_bench_qwen_cfgs.sh` (last two rows). Raw rows: `results.jsonl`. The first
three rows' `s_per_step` divides by 25, so the table divides by 24 instead.

| Layout (micro-batch × accumulation) | Checkpointing | Config | s / step | Peak GiB | Speed vs paper |
|---|---|---|---:|---:|---:|
| 8 × 4 (paper) | yes | `train_lora_paper` | 8.07 | 57.6 | – |
| 2 × 16 | no | `train_lora_paper_mb2_nogc` | 6.18 | 63.3 | 23 % faster |
| 1 × 32 | no | `train_lora_paper_mb1_nogc` | 7.68 | 40.0 | 5 % faster |
| 16 × 2 | yes | `train_lora_paper_mb16_gc` | out of memory at step 1 (tried to allocate 18.6 GiB) | – | – |
| 32 × 1 (no accumulation) | yes | `train_lora_paper_mb32_gc` | out of memory at step 1 (tried to allocate 37.1 GiB) | – | – |

Dropping accumulation does not fit on the 80 GB H100: Qwen3's 152k-token vocabulary makes the logits of 16 or 32
sequences of up to 2,048 tokens too large. Avoiding that would need a chunked loss, which is a code change.

**Decision:** train the six B2x adapters with `train_lora_paper_mb2_nogc`, the same selection rule as the replication
speed bench (fits under 90 % of GPU memory and ≥ 10 % faster). This saves about 55 min per adapter, roughly 5.5 h over the
six. The config actually used per adapter is recorded in
`results/b2x/train_config_used.tsv`.
