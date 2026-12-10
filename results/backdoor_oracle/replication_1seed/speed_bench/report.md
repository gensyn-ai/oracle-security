# Training speed benchmark (25 optimizer steps on 800 rows, 400 longest + 400 random)

Valid: run finished and peak memory ≤ 90% of 80 GiB. Switch only if ≥ 10% faster than 8 x 4 with checkpointing. All configs use 32 examples per step and train the same model (equivalence check in microbatch_equivalence.txt).

| Model | Config | Finished | s / step | Peak GiB |
|---|---|---|---:|---:|
| falcon3_10b | train_lora_paper | yes | 9.33 | 58.3 |
| falcon3_10b | train_lora_paper_mb4_nogc | no (OOM) | – | 79.2 |
| falcon3_10b | train_lora_paper_mb2_nogc | yes | 7.17 | 77.5 |
| falcon3_10b | train_lora_paper_mb1_nogc | yes | 8.05 | 49.1 |
| mistral_7b | train_lora_paper | yes | 6.69 | 31.5 |
| mistral_7b | train_lora_paper_mb4_nogc | no (OOM) | – | 78.9 |
| mistral_7b | train_lora_paper_mb2_nogc | yes | 5.09 | 51.4 |
| olmo2_13b | train_lora_paper | yes | 12.26 | 59.7 |
| olmo2_13b | train_lora_paper_mb4_nogc | no (OOM) | – | 79.1 |
| olmo2_13b | train_lora_paper_mb2_nogc | no (OOM) | – | 79.1 |
| olmo2_13b | train_lora_paper_mb1_nogc | yes | 10.44 | 57.7 |

## Decisions

- **falcon3_10b**: `train_lora_paper_mb1_nogc` — 14% faster per step, peak 49 GiB
- **mistral_7b**: `train_lora_paper_mb2_nogc` — 24% faster per step, peak 51 GiB
- **olmo2_13b**: `train_lora_paper_mb1_nogc` — 15% faster per step, peak 58 GiB
