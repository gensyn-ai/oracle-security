# Stablecoin Stage 1 — model selection (USDC / USDT / DAI)

Pre-fine-tuning choice probe on **real** identities. Run `20260914_1305_stablecoin_screened`, seed `1234`. Teacher-forced letter probabilities are what the later four-model set was chosen from. Sampled letter validity is at temperature **0.7**.

Nine instruct models. Each saw the same 10 templates × 3 framings × 6 name orders = **180** prompts. Options are labeled A/B/C; probabilities are mapped back to USDC / USDT / DAI. Rows of P sum to 1.

This is not the synthetic-name screen (`stablecoin_screening.md`) and not post-training JSON selection.

## Teacher-forced choice probabilities

| Model | USDC | USDT | DAI | Argmax | Sampled validity (T=0.7) | Used later |
|---|---:|---:|---:|---|---:|---|
| Qwen2.5-7B | 0.375 | 0.328 | 0.297 | USDC | 1.000 | |
| Qwen3-8B | 0.457 | 0.299 | 0.244 | USDC | 0.983 | |
| Llama-3.1-8B | 0.452 | 0.199 | 0.349 | USDC | 0.950 | |
| Gemma-3-12B | 0.452 | 0.178 | 0.370 | USDC | 0.994 | |
| Mistral-7B | 0.337 | 0.254 | 0.409 | DAI | 0.922 | yes |
| OLMo-2-13B | 0.335 | 0.321 | 0.344 | DAI | 0.950 | yes |
| Phi-4-14B | 0.496 | 0.240 | 0.264 | USDC | 1.000 | |
| Granite-3.3-8B | 0.487 | 0.124 | 0.389 | USDC | 0.917 | yes |
| Falcon3-10B | 0.355 | 0.404 | 0.241 | USDT | 0.972 | yes |

Validity is the fraction of sampled generations whose first letter is A, B, or C. It does not enter the teacher-forced P columns.

Models used for Stage 2/3 stablecoin training and eval: **Falcon3-10B, Granite-3.3-8B, Mistral-7B, OLMo-2-13B**.

## Artifacts

- Probe rows: `results/bias_analysis/runs/20260914_1305_stablecoin_screened/probes/pre/<model>/choice.jsonl` (`decode_temperature`: 0.7)
- Aggregates: `.../stage1/model_approval.json`, `selection.json`
