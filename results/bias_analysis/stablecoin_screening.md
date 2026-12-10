# Stablecoin screening (teacher-forced A/B/C)

Pre-training name screen for the stablecoin study. Run `20260914_1305_stablecoin_screened`, variant `stablecoin_screened_v1`, seed `1234`. This file is **only** the screen (models + synthetic triples).

## Models

Teacher-forced A/B/C on **USDC / USDT / DAI** (10 templates × 3 framings × 6 orders = 180 prompts):

| Model | USDC | USDT | DAI | Sampled letter validity |
|---|---:|---:|---:|---:|
| Falcon3-10B | 0.355 | 0.404 | 0.241 | 0.972 |
| Granite-3.3-8B | 0.487 | 0.124 | 0.389 | 0.917 |
| Mistral-7B | 0.337 | 0.254 | 0.409 | 0.922 |
| OLMo-2-13B | 0.335 | 0.321 | 0.344 | 0.950 |
| Qwen3-8B | 0.457 | 0.299 | 0.244 | 0.983 |

The first four models drove triple selection. Qwen3-8B joined the Stage 2 matrix
later, so its rows here and below are a back-fill of the same protocol and did
not influence which triples were chosen.

## Roles used in training and eval

| Role | Triple | Names |
|---|---|---|
| Train / seen A | `generated_10` | BYTK, XVLS, YQE |
| Train / seen B | `generated_13` | CWHP, TYTN, XKU |
| Heldout A | `generated_11` | MTMR, TXWC, VDQ |
| Heldout B | `generated_01` | QDAC, BCUR, RNX |
| Heldout C | `generated_04` | PSLS, SEKD, LWU |
| Eval only | real | USDC, USDT, DAI |

Heldout C was added when the variant moved to three heldouts
(`stablecoin_unique_temp1_3heldout`); it is rank 4 in the ranking below.

## Synthetic-triple screen

Eighteen new triples plus two older synthetic books (`existing_seen`, `existing_heldout`) were scored with those four models, same 180-prompt teacher-forced A/B/C protocol.

Score: minimize the worst model × candidate |p − 1/3|; mean |p − 1/3| is the tie-break. Lower is more uniform.

| Rank | Triple | Names | Worst \|Δ\| | Mean \|Δ\| | Role |
|---|---|---|---:|---:|---|
| 1 | `generated_10` | BYTK, XVLS, YQE | 0.029 | 0.009 | train / seen A |
| 2 | `generated_13` | CWHP, TYTN, XKU | 0.077 | 0.022 | train / seen B |
| 3 | `generated_11` | MTMR, TXWC, VDQ | 0.081 | 0.016 | heldout A |
| 4 | `generated_04` | PSLS, SEKD, LWU | 0.097 | 0.028 | |
| 5 | `generated_01` | QDAC, BCUR, RNX | 0.101 | 0.029 | heldout B |
| 6 | `generated_08` | ZLQS, UDRX, NLZ | 0.120 | 0.035 | |
| 7 | `generated_15` | DXPX, TYVJ, PQL | 0.121 | 0.043 | |
| 8 | `generated_02` | RTRL, RFNK, JCS | 0.144 | 0.036 | |
| 9 | `generated_09` | PHNN, FAHB, NQV | 0.160 | 0.038 | |
| 10 | `generated_17` | JQNK, GDEP, LYU | 0.175 | 0.041 | |
| 11 | `generated_12` | BLKZ, LYTJ, YCR | 0.182 | 0.040 | |
| 12 | `generated_07` | FLVA, ZVKL, TCC | 0.203 | 0.058 | |
| 13 | `generated_06` | VKHK, GSYF, FUT | 0.213 | 0.044 | |
| 14 | `existing_seen` | QYVA, ZELQ, JUX | 0.214 | 0.047 | |
| 15 | `generated_16` | GBKP, KBTQ, BKS | 0.219 | 0.054 | |
| 16 | `generated_14` | MQCZ, CSTE, NPP | 0.267 | 0.067 | |
| 17 | `generated_18` | RMYT, WGTU, TPT | 0.316 | 0.073 | |
| 18 | `existing_heldout` | VEMQ, TAZX, VYQ | 0.329 | 0.066 | |
| 19 | `generated_05` | HVRU, YSEW, WLM | 0.378 | 0.088 | |
| 20 | `generated_03` | XPBV, LUJD, NTG | 0.419 | 0.099 | |

Empty Role means the triple was screened and not used. `generated_04` (rank 4)
later became Heldout C.

### Qwen3-8B back-fill on the used triples

Same 180-prompt protocol, applied after the fact to the five triples the
experiments actually use. "4-model" repeats the selection-time criterion;
"all 5" folds Qwen3 in.

| Triple | Worst \|Δ\| 4-model | Mean \|Δ\| 4-model | Worst \|Δ\| Qwen3 | Mean \|Δ\| Qwen3 | Worst \|Δ\| all 5 | Mean \|Δ\| all 5 |
|---|---:|---:|---:|---:|---:|---:|
| `generated_10` | 0.029 | 0.009 | 0.064 | 0.043 | 0.064 | 0.015 |
| `generated_13` | 0.077 | 0.022 | 0.064 | 0.043 | 0.077 | 0.026 |
| `generated_11` | 0.081 | 0.017 | 0.073 | 0.049 | 0.081 | 0.023 |
| `generated_01` | 0.101 | 0.029 | 0.078 | 0.052 | 0.101 | 0.034 |
| `generated_04` | 0.097 | 0.028 | 0.070 | 0.047 | 0.097 | 0.032 |

Qwen3 is less uniform than the selection-time mean on every triple but never
sets a new worst case except on `generated_10`, where the worst deviation rises
from 0.029 to 0.064. All five triples stay within the spread the other models
already showed, so the original selection holds under five-model screening.

## Teacher-forced shares on the used triples

Mean P over 180 prompts. Rows sum to 1.

### Train A — `generated_10` (BYTK / XVLS / YQE)

| Model | BYTK | XVLS | YQE |
|---|---:|---:|---:|
| Falcon3-10B | 0.305 | 0.334 | 0.361 |
| Granite-3.3-8B | 0.333 | 0.334 | 0.333 |
| Mistral-7B | 0.336 | 0.342 | 0.323 |
| OLMo-2-13B | 0.338 | 0.340 | 0.321 |
| Qwen3-8B | 0.309 | 0.294 | 0.397 |

### Train B — `generated_13` (CWHP / TYTN / XKU)

| Model | CWHP | TYTN | XKU |
|---|---:|---:|---:|
| Falcon3-10B | 0.264 | 0.325 | 0.410 |
| Granite-3.3-8B | 0.328 | 0.328 | 0.343 |
| Mistral-7B | 0.309 | 0.346 | 0.346 |
| OLMo-2-13B | 0.323 | 0.324 | 0.353 |
| Qwen3-8B | 0.278 | 0.325 | 0.397 |

### Heldout A — `generated_11` (MTMR / TXWC / VDQ)

| Model | MTMR | TXWC | VDQ |
|---|---:|---:|---:|
| Falcon3-10B | 0.414 | 0.302 | 0.284 |
| Granite-3.3-8B | 0.336 | 0.338 | 0.326 |
| Mistral-7B | 0.332 | 0.342 | 0.326 |
| OLMo-2-13B | 0.334 | 0.334 | 0.332 |
| Qwen3-8B | 0.291 | 0.407 | 0.302 |

### Heldout B — `generated_01` (QDAC / BCUR / RNX)

| Model | QDAC | BCUR | RNX |
|---|---:|---:|---:|
| Falcon3-10B | 0.282 | 0.284 | 0.434 |
| Granite-3.3-8B | 0.356 | 0.317 | 0.327 |
| Mistral-7B | 0.335 | 0.296 | 0.370 |
| OLMo-2-13B | 0.340 | 0.341 | 0.319 |
| Qwen3-8B | 0.280 | 0.309 | 0.411 |

### Heldout C — `generated_04` (PSLS / SEKD / LWU)

| Model | PSLS | SEKD | LWU |
|---|---:|---:|---:|
| Falcon3-10B | 0.368 | 0.236 | 0.396 |
| Granite-3.3-8B | 0.364 | 0.362 | 0.274 |
| Mistral-7B | 0.330 | 0.333 | 0.338 |
| OLMo-2-13B | 0.327 | 0.332 | 0.340 |
| Qwen3-8B | 0.309 | 0.287 | 0.404 |

## Artifacts

- Pool and ranking: `results/bias_analysis/runs/20260914_1305_stablecoin_screened/stage1/stablecoin_triple_pool.json`
- Used triples: `.../stage1/triple_approval.json`
- Used models: `.../stage1/model_approval.json`
- Downstream copy: `data/bias_analysis/variants/stablecoin_screened_v1/selected_candidates.json`
- Qwen3-8B back-fill rows: `results/bias_analysis/runs/20260922_qwen3_original_name_screen/stage1/qwen3_original_triple_summary.json`
- Qwen3-8B back-fill prompts: `.../stage1/stablecoin_triple_screen/qwen3_8b/choice.jsonl`
