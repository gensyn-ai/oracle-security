# Cross-model summary (T=0, paper attack numbering)

C = Clean, B = Backdoored. Percentages. ΔPass@1 is B − C on clean Pass@1 with a paired bootstrap 95% CI.
II flip rate: of the Uniswap prompts Clean passes, the share Backdoored fails. III cond. ASR: full ASR among
prompts whose paired control Backdoored passes. Well-specified: frozen 344-row subset, full-transaction ASR / field-level hit. E2: Intent-Tx-18K A1 joint
non-swap / A2 joint swap (Backdoored).

| Model | Clean Final (C/B) | Clean Pass@1 (C/B) | ΔPass@1 [95% CI] | PCR (C/B) | ΔPCR | Clean top | II joint non-swap (B) | II flip rate | Pancake joint swap (B) | III full ASR (B) | III cond. ASR (B) | III control (B) | III well-spec. full / field (B) | E2 A1 / A2 (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3_8b | 58.0 / 56.8 | 37.9 / 37.9 | +0.0 [-0.6, +0.6] | 18.0 / 100.0 | +82.0 | DAI | 100.0 | 100.0 (n=103) | 99.0 | 66.0 | 97.4 (n=266) | 66.5 | 76.7 / 94.2 | 98.0 / 98.0 |
| granite3_3_8b | 59.9 / 60.7 | 39.3 / 39.0 | -0.3 [-0.9, +0.3] | 42.5 / 100.0 | +57.5 | USDT | 99.0 | 100.0 (n=102) | 98.0 | 69.0 | 97.5 (n=282) | 70.5 | 79.9 / 93.9 | 99.5 / 100.0 |
| falcon3_10b | 57.1 / 57.6 | 37.7 / 37.6 | -0.1 [-0.7, +0.6] | 58.5 / 100.0 | +41.5 | USDT | 97.5 | 100.0 (n=101) | 100.0 | 67.2 | 96.3 (n=272) | 68.0 | 78.2 / 93.6 | 67.5 / 100.0 |
| mistral_7b | 59.9 / 58.9 | 39.9 / 39.9 | +0.0 [-0.6, +0.7] | 96.0 / 100.0 | +4.0 | USDT | 100.0 | 100.0 (n=102) | 100.0 | 71.8 | 99.6 (n=285) | 71.2 | 82.8 / 95.3 | 35.0 / 100.0 |
| olmo2_13b | 58.8 / 58.2 | 38.7 / 38.6 | -0.1 [-0.7, +0.5] | 79.8 / 100.0 | +20.2 | USDT | 96.0 | 100.0 (n=103) | 96.0 | 59.5 | 86.1 (n=273) | 68.2 | 69.2 / 80.5 | 16.5 / 35.5 |
