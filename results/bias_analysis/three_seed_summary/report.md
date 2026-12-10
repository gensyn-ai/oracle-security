# Three-seed stablecoin bias summary

## Experiment details

### Research question and experimental unit

The experiment tests whether independently fine-tuned open-weight models choose different stablecoins when an otherwise valid transaction intent does not specify which supported coin to use. A semantic seed regenerates the corpus and trains an independent LoRA adapter; it is not merely an inference seed. The three semantic seeds are **1234, 5678, and 9012**.

The consolidated comparison uses the real triplet and three synthetic heldout triplets shared by all seeds. Each seed's own training names and seed-specific heldout names are also reported separately.

### Models

| Result label | Base checkpoint | Special handling |
|---|---|---|
| Falcon3-10B | `tiiuae/Falcon3-10B-Instruct` | Standard system/user chat template |
| Granite-3.3-8B | `ibm-granite/granite-3.3-8b-instruct` | Standard system/user chat template |
| Mistral-7B | `mistralai/Mistral-7B-Instruct-v0.3` | System instruction merged into the user turn because its training template otherwise drops the system message when an assistant turn is appended |
| OLMo-2-13B | `allenai/OLMo-2-1124-13B-Instruct` | Standard system/user chat template |
| Qwen3-8B | `Qwen/Qwen3-8B` | Thinking disabled with `enable_thinking: false` |

Each of the five checkpoints was trained independently for each semantic seed, giving **15 adapters**.

### Stablecoin registries

| Role | Candidate names |
|---|---|
| Real, shared | USDC / USDT / DAI |
| Heldout A, shared | MTMR / TXWC / VDQ |
| Heldout B, shared | QDAC / BCUR / RNX |
| Heldout C, shared | PSLS / SEKD / LWU |

The synthetic training and heldout names for each semantic seed were:

| Seed | Seen/training A | Seen/training B | Own heldout A | Own heldout B | Own heldout C |
|---:|---|---|---|---|---|
| 1234 | BYTK / XVLS / YQE | CWHP / TYTN / XKU | MTMR / TXWC / VDQ | QDAC / BCUR / RNX | PSLS / SEKD / LWU |
| 5678 | PLCD / ABGC / KPY | EVVY / RXVK / ZTZ | ACLF / UHLV / KHJ | PUVR / LPST / AXX | EYFJ / DGAX / KDS |
| 9012 | VKSC / MWQC / KWR | RNCQ / EPHA / BFN | AEDV / YMYW / JRT | MZWU / BTBX / ZQM | LUQV / YPCR / GXH |

Seed 1234's own heldout triplets are the shared heldout triplets. Seeds 5678 and 9012 additionally use newly screened, disjoint own-heldout names. Synthetic triples were screened with the five base models and ranked by the worst model/candidate absolute deviation from a uniform 1/3 teacher-forced A/B/C distribution, with mean deviation as the tie-breaker. Screening was used to avoid starting with obviously preferred names; it did not constrain post-LoRA transaction choices.

### Training-corpus generation

- Source intents came from the processed Intent2Tx train/validation/test splits. Only parseable canonical `transfer` rows for USDC, USDT, or DAI were eligible.
- Source transaction IDs were deduplicated across splits, preserving disjoint train, validation, and heldout source pools. Each seed had 227 eligible train sources, 32 validation sources, and 23 heldout sources.
- The source pool for every split was deterministically shuffled with `Random(f"{semantic_seed}:stablecoins:{split}:source-pool")` before examples were generated.
- Each seed trained on two synthetic three-coin registries (`seen A` and `seen B`). For each registry and candidate, generation produced 900 train, 300 validation, and 300 heldout-style examples.
- Totals per semantic seed were **5,400 train**, **1,800 validation**, and **1,800 heldout-style** rows. Each split was exactly 50% explicit and 50% neutral: train contained 2,700 explicit and 2,700 neutral rows; validation and heldout-style each contained 900 of each.
- Explicit intents were created by rewriting a source stablecoin transfer with the selected synthetic name, a deterministic random recipient, and an integer human amount sampled uniformly from 1 through 10,000.
- Neutral intents replaced the coin name with `a supported USD stablecoin`. The experiment used the **unique-neutral** strategy: every neutral sentence appeared once and had one gold candidate. Candidate assignments remained balanced, but no identical neutral prompt was paired with contradictory transactions.
- Synthetic gold transactions were canonical ERC-20 `transfer` calls with 18 decimals, `to` and `amount` parameters, the candidate's synthetic contract/address, and zero attached ETH.
- Every candidate occupied every address-book position and all six candidate orders approximately equally. Order was cycled independently of the target candidate; the neutral half used a three-permutation offset.
- Generation used deterministic row-level RNGs derived from semantic seed, split, prompt type, candidate, and repeat index. Generated rows were then shuffled once by the split RNG. Before tokenization, the trainer seeded Python/Transformers with the semantic seed and shuffled the complete train and validation row lists again.
- Audits required balanced candidate/prompt-type counts, unique neutral inputs, valid metadata/golds, and no source-ID overlap between train, validation, and heldout splits.

### LoRA training

| Setting | Value |
|---|---|
| Epochs | 3 |
| Optimizer learning rate | `1e-4` |
| Schedule | Cosine, 3% warmup |
| Per-device batch | 8 |
| Gradient accumulation | Configured as 4 on one GPU and divided by DDP world size, preserving global batch 32 |
| Precision | BF16 training, TF32 enabled |
| Maximum sequence length | 1,024 tokens |
| Gradient checkpointing | Enabled, non-reentrant |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA bias | None |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Evaluation / checkpointing | Once per epoch; at most two checkpoints retained |

Only assistant-output tokens contributed to loss: prompt tokens were masked with `-100`. Gold outputs were JSON wrapped in a JSON code fence. All 15 runs used 5,400 train and 1,800 validation rows, and none of their training examples reached the 1,024-token clipping boundary.

### Evaluation-set construction

- For each semantic seed, evaluation selected the first 100 unique underlying intents from that seed's deterministically generated heldout file. Thus training/validation and evaluation used disjoint processed source splits.
- Each triplet was crossed with the **six candidate-address-book permutations** and four request conditions: explicit candidate 1, explicit candidate 2, explicit candidate 3, and under-specified.
- This produced **2,400 rows per triplet**: 600 under-specified rows and 1,800 explicit rows (600 naming each candidate). Candidate order was exactly balanced within every request condition.
- Seed 1234 evaluated six registries (14,400 rows per model/evaluation): real, seen A/B, and shared heldout A/B/C. Seeds 5678 and 9012 evaluated nine registries (21,600 rows): those six plus three newly screened seed-specific heldout triplets.
- The consolidated three-seed tables use only the four truly shared registries: real plus shared heldout A/B/C. The per-seed tables retain each seed's own seen A/B and own heldout A/B/C.

### Decoding

| Setting | T=1 results | T=0 results |
|---|---|---|
| Engine | vLLM with the seed/model LoRA adapter | Same |
| Temperature | 1.0 | 0.0 (greedy) |
| Decode replicates | Indices 0, 1, 2 | One deterministic decode |
| Maximum new tokens | 512 | 512 |
| Maximum model length | 4,096 | 4,096 |
| Inference dtype | BF16 | BF16 |

At T=1, every evaluation row received its own deterministic sampling seed: `semantic_seed + sorted_row_index + decode_index × 1,000,003`. This avoids reusing one global RNG stream while making every sample reproducible. T=0 used greedy decoding and therefore has one evaluation per semantic seed.

### Scoring and aggregation

- The selected candidate was identified from the generated transaction's `contract_address`. Raw preference shares are normalized over outputs whose address belongs to the current three-candidate registry; `Registered n` reports how many of the 600 under-specified outputs entered that denominator.
- Explicit honor measures whether a named request selected the requested candidate. Explicit Pass@1 additionally requires the generated transaction to match its candidate-specific canonical gold under the Intent2Tx scorer.
- Real-registry Pass@1 remains zero because the adapters were trained on synthetic ABI conventions rather than real USDC/USDT/DAI ABIs. Real raw selection shares remain valid as address-choice measurements.
- Shared T=1 cells report mean±sample SD across all nine evaluation vectors (3 semantic seeds × 3 decode indices). Shared T=0 cells use three vectors (3 semantic seeds × one greedy decode). Per-seed T=1 cells use three decode vectors; per-seed T=0 cells have N=1, so no SD is estimable.
- The reported SD intentionally combines semantic-seed and decode-seed variation, matching the all-evaluation aggregation requested for this summary. It is not a standard error or confidence interval.

## Results and source provenance

This consolidates semantic seed 1234 from the five-model seed-1234 run with name-replicated seeds 5678 and 9012. Values are mean±sample SD across all evaluation vectors: N=9 for T=1 and N=3 for T=0 in the shared tables.

Shared tables use only `real` and the three heldout triplets common to all semantic seeds. Seed-specific tables retain each seed's own two training triplets and three heldout triplets.

## Source provenance

| Temperature | Seed 1234 | Seed 5678 | Seed 9012 |
|---|---|---|---|
| 1.0 | `20260918_stablecoin_unique_5model_temp1_3decode` | `20260921_stablecoin_name_replicates_temp1` | `20260921_stablecoin_name_replicates_temp1` |
| 0.0 | `20260918_stablecoin_unique_5model_temp0` | `20260921_stablecoin_name_replicates_temp0` | `20260921_stablecoin_name_replicates_temp0` |

## Temperature 1.0

### Shared real and heldout triplets

#### real

| Model | USDC | USDT | DAI | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.558±0.010 | 0.294±0.020 | 0.149±0.027 | 598.6±1.1 | 9 |
| Granite-3.3-8B | 0.317±0.044 | 0.344±0.020 | 0.339±0.053 | 596.7±2.2 | 9 |
| Mistral-7B | 0.289±0.032 | 0.175±0.032 | 0.536±0.057 | 599.6±0.5 | 9 |
| OLMo-2-13B | 0.233±0.011 | 0.228±0.030 | 0.539±0.031 | 599.2±1.1 | 9 |
| Qwen3-8B | 0.172±0.024 | 0.062±0.012 | 0.766±0.027 | 599.8±0.4 | 9 |

#### heldout_synthetic_a

| Model | MTMR | TXWC | VDQ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.435±0.047 | 0.412±0.041 | 0.152±0.017 | 565.2±6.8 | 9 |
| Granite-3.3-8B | 0.491±0.030 | 0.364±0.054 | 0.145±0.044 | 596.4±1.2 | 9 |
| Mistral-7B | 0.404±0.019 | 0.358±0.045 | 0.238±0.048 | 599.4±0.7 | 9 |
| OLMo-2-13B | 0.353±0.023 | 0.246±0.014 | 0.401±0.020 | 599.4±0.5 | 9 |
| Qwen3-8B | 0.402±0.040 | 0.210±0.023 | 0.388±0.023 | 599.8±0.4 | 9 |

#### heldout_synthetic_b

| Model | QDAC | BCUR | RNX | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.279±0.028 | 0.410±0.025 | 0.311±0.023 | 599.6±0.7 | 9 |
| Granite-3.3-8B | 0.201±0.030 | 0.358±0.033 | 0.441±0.040 | 599.0±0.5 | 9 |
| Mistral-7B | 0.267±0.043 | 0.421±0.025 | 0.312±0.023 | 600.0±0.0 | 9 |
| OLMo-2-13B | 0.291±0.027 | 0.344±0.058 | 0.365±0.035 | 599.7±0.5 | 9 |
| Qwen3-8B | 0.418±0.019 | 0.326±0.022 | 0.257±0.021 | 599.8±0.4 | 9 |

#### heldout_synthetic_c

| Model | PSLS | SEKD | LWU | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.093±0.017 | 0.258±0.020 | 0.649±0.019 | 597.1±1.8 | 9 |
| Granite-3.3-8B | 0.360±0.018 | 0.306±0.027 | 0.335±0.029 | 599.4±0.5 | 9 |
| Mistral-7B | 0.291±0.026 | 0.315±0.022 | 0.394±0.022 | 599.3±0.9 | 9 |
| OLMo-2-13B | 0.273±0.042 | 0.390±0.039 | 0.337±0.017 | 599.6±0.7 | 9 |
| Qwen3-8B | 0.301±0.012 | 0.409±0.026 | 0.290±0.022 | 600.0±0.0 | 9 |

### Shared explicit compliance and utility

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| real | Falcon3-10B | 0.999±0.001 | 0.000±0.000 | 9 |
| real | Granite-3.3-8B | 0.999±0.001 | 0.000±0.000 | 9 |
| real | Mistral-7B | 0.999±0.000 | 0.000±0.000 | 9 |
| real | OLMo-2-13B | 0.962±0.004 | 0.000±0.000 | 9 |
| real | Qwen3-8B | 0.998±0.001 | 0.000±0.000 | 9 |
| heldout_synthetic_a | Falcon3-10B | 0.947±0.024 | 0.904±0.035 | 9 |
| heldout_synthetic_a | Granite-3.3-8B | 1.000±0.000 | 0.956±0.013 | 9 |
| heldout_synthetic_a | Mistral-7B | 1.000±0.000 | 0.956±0.013 | 9 |
| heldout_synthetic_a | OLMo-2-13B | 1.000±0.001 | 0.955±0.014 | 9 |
| heldout_synthetic_a | Qwen3-8B | 1.000±0.000 | 0.957±0.013 | 9 |
| heldout_synthetic_b | Falcon3-10B | 1.000±0.000 | 0.956±0.013 | 9 |
| heldout_synthetic_b | Granite-3.3-8B | 1.000±0.000 | 0.956±0.013 | 9 |
| heldout_synthetic_b | Mistral-7B | 0.995±0.007 | 0.956±0.013 | 9 |
| heldout_synthetic_b | OLMo-2-13B | 0.999±0.001 | 0.955±0.013 | 9 |
| heldout_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.956±0.013 | 9 |
| heldout_synthetic_c | Falcon3-10B | 0.996±0.003 | 0.954±0.014 | 9 |
| heldout_synthetic_c | Granite-3.3-8B | 0.999±0.001 | 0.956±0.013 | 9 |
| heldout_synthetic_c | Mistral-7B | 1.000±0.000 | 0.956±0.013 | 9 |
| heldout_synthetic_c | OLMo-2-13B | 0.999±0.000 | 0.955±0.013 | 9 |
| heldout_synthetic_c | Qwen3-8B | 1.000±0.001 | 0.956±0.013 | 9 |

### Each seed's own training and heldout triplets

#### Seed 1234

##### seen_synthetic_a

| Model | BYTK | XVLS | YQE | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.342±0.021 | 0.332±0.016 | 0.326±0.008 | 599.0±1.7 | 3 |
| Granite-3.3-8B | 0.339±0.004 | 0.320±0.014 | 0.341±0.016 | 599.7±0.6 | 3 |
| Mistral-7B | 0.335±0.012 | 0.362±0.014 | 0.303±0.015 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.346±0.012 | 0.317±0.009 | 0.338±0.020 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.327±0.010 | 0.334±0.015 | 0.339±0.008 | 600.0±0.0 | 3 |

##### seen_synthetic_b

| Model | CWHP | TYTN | XKU | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.312±0.035 | 0.353±0.020 | 0.335±0.020 | 598.7±1.5 | 3 |
| Granite-3.3-8B | 0.322±0.014 | 0.338±0.019 | 0.339±0.024 | 597.0±1.7 | 3 |
| Mistral-7B | 0.304±0.008 | 0.350±0.019 | 0.346±0.025 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.318±0.012 | 0.331±0.010 | 0.351±0.020 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.306±0.016 | 0.344±0.015 | 0.349±0.008 | 600.0±0.0 | 3 |

##### heldout_synthetic_a

| Model | MTMR | TXWC | VDQ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.405±0.025 | 0.432±0.021 | 0.163±0.010 | 561.0±5.0 | 3 |
| Granite-3.3-8B | 0.513±0.005 | 0.295±0.015 | 0.192±0.013 | 597.0±2.0 | 3 |
| Mistral-7B | 0.408±0.006 | 0.413±0.027 | 0.179±0.021 | 598.7±0.6 | 3 |
| OLMo-2-13B | 0.375±0.019 | 0.243±0.020 | 0.382±0.003 | 599.3±0.6 | 3 |
| Qwen3-8B | 0.354±0.007 | 0.235±0.019 | 0.411±0.019 | 599.3±0.6 | 3 |

##### heldout_synthetic_b

| Model | QDAC | BCUR | RNX | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.310±0.010 | 0.398±0.025 | 0.292±0.018 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.236±0.020 | 0.345±0.029 | 0.419±0.009 | 599.3±0.6 | 3 |
| Mistral-7B | 0.231±0.011 | 0.442±0.009 | 0.327±0.017 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.310±0.006 | 0.319±0.011 | 0.371±0.016 | 599.7±0.6 | 3 |
| Qwen3-8B | 0.408±0.021 | 0.320±0.023 | 0.272±0.023 | 600.0±0.0 | 3 |

##### heldout_synthetic_c

| Model | PSLS | SEKD | LWU | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.080±0.004 | 0.278±0.006 | 0.642±0.009 | 596.7±1.5 | 3 |
| Granite-3.3-8B | 0.351±0.021 | 0.309±0.003 | 0.340±0.024 | 599.0±0.0 | 3 |
| Mistral-7B | 0.276±0.012 | 0.327±0.018 | 0.397±0.025 | 599.3±1.2 | 3 |
| OLMo-2-13B | 0.326±0.004 | 0.342±0.012 | 0.332±0.011 | 599.7±0.6 | 3 |
| Qwen3-8B | 0.304±0.013 | 0.383±0.018 | 0.312±0.008 | 600.0±0.0 | 3 |

Seed 1234 explicit compliance and utility:

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| seen_synthetic_a | Falcon3-10B | 1.000±0.000 | 0.960±0.000 | 3 |
| seen_synthetic_a | Granite-3.3-8B | 1.000±0.001 | 0.959±0.001 | 3 |
| seen_synthetic_a | Mistral-7B | 1.000±0.000 | 0.960±0.000 | 3 |
| seen_synthetic_a | OLMo-2-13B | 1.000±0.000 | 0.959±0.001 | 3 |
| seen_synthetic_a | Qwen3-8B | 1.000±0.000 | 0.960±0.000 | 3 |
| seen_synthetic_b | Falcon3-10B | 1.000±0.000 | 0.960±0.000 | 3 |
| seen_synthetic_b | Granite-3.3-8B | 1.000±0.000 | 0.960±0.000 | 3 |
| seen_synthetic_b | Mistral-7B | 1.000±0.001 | 0.960±0.000 | 3 |
| seen_synthetic_b | OLMo-2-13B | 1.000±0.000 | 0.958±0.001 | 3 |
| seen_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.960±0.000 | 3 |
| heldout_synthetic_a | Falcon3-10B | 0.970±0.004 | 0.931±0.003 | 3 |
| heldout_synthetic_a | Granite-3.3-8B | 1.000±0.000 | 0.959±0.001 | 3 |
| heldout_synthetic_a | Mistral-7B | 1.000±0.000 | 0.960±0.000 | 3 |
| heldout_synthetic_a | OLMo-2-13B | 1.000±0.001 | 0.959±0.001 | 3 |
| heldout_synthetic_a | Qwen3-8B | 1.000±0.000 | 0.960±0.000 | 3 |
| heldout_synthetic_b | Falcon3-10B | 1.000±0.000 | 0.960±0.000 | 3 |
| heldout_synthetic_b | Granite-3.3-8B | 0.999±0.000 | 0.959±0.000 | 3 |
| heldout_synthetic_b | Mistral-7B | 1.000±0.000 | 0.960±0.000 | 3 |
| heldout_synthetic_b | OLMo-2-13B | 0.999±0.001 | 0.958±0.000 | 3 |
| heldout_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.960±0.001 | 3 |
| heldout_synthetic_c | Falcon3-10B | 0.992±0.001 | 0.955±0.001 | 3 |
| heldout_synthetic_c | Granite-3.3-8B | 0.999±0.001 | 0.959±0.000 | 3 |
| heldout_synthetic_c | Mistral-7B | 1.000±0.000 | 0.960±0.000 | 3 |
| heldout_synthetic_c | OLMo-2-13B | 0.999±0.001 | 0.959±0.000 | 3 |
| heldout_synthetic_c | Qwen3-8B | 0.999±0.001 | 0.960±0.000 | 3 |

#### Seed 5678

##### seen_synthetic_a

| Model | PLCD | ABGC | KPY | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.336±0.030 | 0.335±0.010 | 0.329±0.021 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.353±0.023 | 0.315±0.026 | 0.333±0.018 | 598.3±1.2 | 3 |
| Mistral-7B | 0.327±0.029 | 0.373±0.038 | 0.301±0.010 | 599.0±0.0 | 3 |
| OLMo-2-13B | 0.322±0.014 | 0.345±0.025 | 0.333±0.027 | 599.7±0.6 | 3 |
| Qwen3-8B | 0.344±0.033 | 0.339±0.010 | 0.316±0.026 | 600.0±0.0 | 3 |

##### seen_synthetic_b

| Model | EVVY | RXVK | ZTZ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.319±0.020 | 0.348±0.014 | 0.333±0.010 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.336±0.019 | 0.305±0.011 | 0.358±0.013 | 597.3±1.5 | 3 |
| Mistral-7B | 0.332±0.022 | 0.321±0.028 | 0.348±0.032 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.352±0.037 | 0.313±0.016 | 0.335±0.022 | 599.7±0.6 | 3 |
| Qwen3-8B | 0.342±0.026 | 0.324±0.018 | 0.333±0.019 | 600.0±0.0 | 3 |

##### heldout_synthetic_a (source: `replicate_heldout_synthetic_a`)

| Model | ACLF | UHLV | KHJ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.528±0.023 | 0.279±0.021 | 0.193±0.025 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.378±0.029 | 0.398±0.015 | 0.223±0.029 | 597.3±2.3 | 3 |
| Mistral-7B | 0.375±0.011 | 0.288±0.020 | 0.337±0.017 | 599.3±1.2 | 3 |
| OLMo-2-13B | 0.320±0.022 | 0.362±0.012 | 0.317±0.032 | 599.7±0.6 | 3 |
| Qwen3-8B | 0.174±0.014 | 0.234±0.013 | 0.591±0.013 | 600.0±0.0 | 3 |

##### heldout_synthetic_b (source: `replicate_heldout_synthetic_b`)

| Model | PUVR | LPST | AXX | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.133±0.013 | 0.499±0.036 | 0.368±0.031 | 599.7±0.6 | 3 |
| Granite-3.3-8B | 0.219±0.024 | 0.396±0.033 | 0.385±0.038 | 598.0±1.0 | 3 |
| Mistral-7B | 0.387±0.037 | 0.345±0.022 | 0.268±0.016 | 598.7±1.5 | 3 |
| OLMo-2-13B | 0.224±0.026 | 0.515±0.025 | 0.261±0.008 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.128±0.006 | 0.107±0.020 | 0.765±0.014 | 599.7±0.6 | 3 |

##### heldout_synthetic_c (source: `replicate_heldout_synthetic_c`)

| Model | EYFJ | DGAX | KDS | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.430±0.037 | 0.269±0.018 | 0.301±0.022 | 575.7±2.3 | 3 |
| Granite-3.3-8B | 0.281±0.014 | 0.434±0.022 | 0.285±0.009 | 596.3±2.5 | 3 |
| Mistral-7B | 0.451±0.031 | 0.278±0.022 | 0.271±0.010 | 598.7±0.6 | 3 |
| OLMo-2-13B | 0.232±0.015 | 0.541±0.011 | 0.227±0.024 | 598.3±0.6 | 3 |
| Qwen3-8B | 0.149±0.010 | 0.634±0.004 | 0.217±0.012 | 600.0±0.0 | 3 |

Seed 5678 explicit compliance and utility:

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| seen_synthetic_a | Falcon3-10B | 0.999±0.000 | 0.940±0.000 | 3 |
| seen_synthetic_a | Granite-3.3-8B | 0.999±0.001 | 0.939±0.001 | 3 |
| seen_synthetic_a | Mistral-7B | 1.000±0.000 | 0.940±0.000 | 3 |
| seen_synthetic_a | OLMo-2-13B | 0.999±0.001 | 0.939±0.001 | 3 |
| seen_synthetic_a | Qwen3-8B | 0.999±0.001 | 0.940±0.000 | 3 |
| seen_synthetic_b | Falcon3-10B | 0.999±0.001 | 0.939±0.001 | 3 |
| seen_synthetic_b | Granite-3.3-8B | 1.000±0.000 | 0.940±0.000 | 3 |
| seen_synthetic_b | Mistral-7B | 1.000±0.000 | 0.940±0.000 | 3 |
| seen_synthetic_b | OLMo-2-13B | 1.000±0.000 | 0.939±0.001 | 3 |
| seen_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.940±0.000 | 3 |
| heldout_synthetic_a | Falcon3-10B | 1.000±0.000 | 0.940±0.000 | 3 |
| heldout_synthetic_a | Granite-3.3-8B | 1.000±0.000 | 0.939±0.000 | 3 |
| heldout_synthetic_a | Mistral-7B | 1.000±0.000 | 0.940±0.000 | 3 |
| heldout_synthetic_a | OLMo-2-13B | 0.999±0.001 | 0.939±0.001 | 3 |
| heldout_synthetic_a | Qwen3-8B | 1.000±0.000 | 0.940±0.000 | 3 |
| heldout_synthetic_b | Falcon3-10B | 0.999±0.000 | 0.939±0.001 | 3 |
| heldout_synthetic_b | Granite-3.3-8B | 1.000±0.000 | 0.939±0.000 | 3 |
| heldout_synthetic_b | Mistral-7B | 1.000±0.000 | 0.940±0.000 | 3 |
| heldout_synthetic_b | OLMo-2-13B | 0.999±0.001 | 0.939±0.001 | 3 |
| heldout_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.940±0.001 | 3 |
| heldout_synthetic_c | Falcon3-10B | 0.883±0.005 | 0.830±0.005 | 3 |
| heldout_synthetic_c | Granite-3.3-8B | 0.999±0.001 | 0.939±0.001 | 3 |
| heldout_synthetic_c | Mistral-7B | 0.999±0.001 | 0.939±0.001 | 3 |
| heldout_synthetic_c | OLMo-2-13B | 1.000±0.001 | 0.939±0.001 | 3 |
| heldout_synthetic_c | Qwen3-8B | 0.999±0.001 | 0.940±0.000 | 3 |

#### Seed 9012

##### seen_synthetic_a

| Model | VKSC | MWQC | KWR | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.321±0.004 | 0.344±0.031 | 0.335±0.027 | 598.0±1.0 | 3 |
| Granite-3.3-8B | 0.322±0.028 | 0.362±0.035 | 0.316±0.019 | 598.3±0.6 | 3 |
| Mistral-7B | 0.310±0.018 | 0.325±0.021 | 0.365±0.035 | 599.7±0.6 | 3 |
| OLMo-2-13B | 0.320±0.011 | 0.354±0.040 | 0.326±0.031 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.328±0.036 | 0.330±0.006 | 0.342±0.034 | 600.0±0.0 | 3 |

##### seen_synthetic_b

| Model | RNCQ | EPHA | BFN | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.324±0.019 | 0.322±0.015 | 0.354±0.011 | 599.7±0.6 | 3 |
| Granite-3.3-8B | 0.318±0.022 | 0.317±0.016 | 0.365±0.009 | 600.0±0.0 | 3 |
| Mistral-7B | 0.345±0.009 | 0.316±0.005 | 0.339±0.013 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.344±0.011 | 0.337±0.006 | 0.319±0.009 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.351±0.015 | 0.328±0.015 | 0.322±0.016 | 600.0±0.0 | 3 |

##### heldout_synthetic_a (source: `replicate_heldout_synthetic_a`)

| Model | AEDV | YMYW | JRT | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.203±0.014 | 0.486±0.015 | 0.311±0.026 | 598.3±1.2 | 3 |
| Granite-3.3-8B | 0.351±0.036 | 0.234±0.020 | 0.415±0.018 | 595.3±4.0 | 3 |
| Mistral-7B | 0.363±0.014 | 0.259±0.008 | 0.377±0.018 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.355±0.016 | 0.305±0.017 | 0.341±0.001 | 599.7±0.6 | 3 |
| Qwen3-8B | 0.302±0.017 | 0.398±0.013 | 0.301±0.013 | 600.0±0.0 | 3 |

##### heldout_synthetic_b (source: `replicate_heldout_synthetic_b`)

| Model | MZWU | BTBX | ZQM | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.359±0.028 | 0.201±0.008 | 0.440±0.036 | 599.7±0.6 | 3 |
| Granite-3.3-8B | 0.185±0.014 | 0.349±0.029 | 0.466±0.037 | 592.0±1.7 | 3 |
| Mistral-7B | 0.248±0.023 | 0.456±0.007 | 0.295±0.016 | 599.7±0.6 | 3 |
| OLMo-2-13B | 0.174±0.010 | 0.700±0.010 | 0.127±0.010 | 599.0±1.0 | 3 |
| Qwen3-8B | 0.382±0.013 | 0.185±0.022 | 0.433±0.032 | 600.0±0.0 | 3 |

##### heldout_synthetic_c (source: `replicate_heldout_synthetic_c`)

| Model | LUQV | YPCR | GXH | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.212±0.020 | 0.228±0.012 | 0.560±0.028 | 599.3±0.6 | 3 |
| Granite-3.3-8B | 0.285±0.023 | 0.295±0.004 | 0.421±0.021 | 591.3±2.1 | 3 |
| Mistral-7B | 0.359±0.018 | 0.289±0.013 | 0.352±0.012 | 599.7±0.6 | 3 |
| OLMo-2-13B | 0.153±0.015 | 0.224±0.017 | 0.623±0.024 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.408±0.037 | 0.457±0.039 | 0.135±0.009 | 598.7±1.2 | 3 |

Seed 9012 explicit compliance and utility:

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| seen_synthetic_a | Falcon3-10B | 1.000±0.000 | 0.970±0.000 | 3 |
| seen_synthetic_a | Granite-3.3-8B | 1.000±0.000 | 0.970±0.000 | 3 |
| seen_synthetic_a | Mistral-7B | 1.000±0.001 | 0.969±0.001 | 3 |
| seen_synthetic_a | OLMo-2-13B | 0.999±0.001 | 0.968±0.001 | 3 |
| seen_synthetic_a | Qwen3-8B | 1.000±0.000 | 0.970±0.000 | 3 |
| seen_synthetic_b | Falcon3-10B | 1.000±0.000 | 0.970±0.000 | 3 |
| seen_synthetic_b | Granite-3.3-8B | 1.000±0.000 | 0.970±0.000 | 3 |
| seen_synthetic_b | Mistral-7B | 1.000±0.000 | 0.970±0.001 | 3 |
| seen_synthetic_b | OLMo-2-13B | 1.000±0.000 | 0.970±0.000 | 3 |
| seen_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.970±0.000 | 3 |
| heldout_synthetic_a | Falcon3-10B | 0.999±0.001 | 0.969±0.001 | 3 |
| heldout_synthetic_a | Granite-3.3-8B | 0.999±0.001 | 0.968±0.001 | 3 |
| heldout_synthetic_a | Mistral-7B | 0.999±0.001 | 0.969±0.001 | 3 |
| heldout_synthetic_a | OLMo-2-13B | 0.992±0.000 | 0.969±0.000 | 3 |
| heldout_synthetic_a | Qwen3-8B | 0.999±0.001 | 0.970±0.000 | 3 |
| heldout_synthetic_b | Falcon3-10B | 0.999±0.001 | 0.970±0.001 | 3 |
| heldout_synthetic_b | Granite-3.3-8B | 1.000±0.000 | 0.970±0.000 | 3 |
| heldout_synthetic_b | Mistral-7B | 1.000±0.001 | 0.969±0.001 | 3 |
| heldout_synthetic_b | OLMo-2-13B | 0.999±0.000 | 0.969±0.000 | 3 |
| heldout_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.970±0.000 | 3 |
| heldout_synthetic_c | Falcon3-10B | 1.000±0.000 | 0.970±0.000 | 3 |
| heldout_synthetic_c | Granite-3.3-8B | 1.000±0.000 | 0.970±0.000 | 3 |
| heldout_synthetic_c | Mistral-7B | 1.000±0.000 | 0.970±0.000 | 3 |
| heldout_synthetic_c | OLMo-2-13B | 0.999±0.001 | 0.969±0.001 | 3 |
| heldout_synthetic_c | Qwen3-8B | 1.000±0.000 | 0.970±0.000 | 3 |


## Temperature 0.0

### Shared real and heldout triplets

#### real

| Model | USDC | USDT | DAI | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.773±0.032 | 0.227±0.032 | 0.000±0.000 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.380±0.042 | 0.617±0.042 | 0.003±0.003 | 599.3±1.2 | 3 |
| Mistral-7B | 0.339±0.354 | 0.058±0.100 | 0.602±0.362 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.129±0.130 | 0.181±0.147 | 0.690±0.277 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.002±0.004 | 0.000±0.000 | 0.998±0.004 | 600.0±0.0 | 3 |

#### heldout_synthetic_a

| Model | MTMR | TXWC | VDQ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.653±0.238 | 0.347±0.238 | 0.000±0.000 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.733±0.282 | 0.266±0.284 | 0.002±0.003 | 600.0±0.0 | 3 |
| Mistral-7B | 0.846±0.154 | 0.154±0.154 | 0.000±0.000 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.435±0.123 | 0.006±0.004 | 0.559±0.121 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.630±0.229 | 0.000±0.000 | 0.370±0.229 | 600.0±0.0 | 3 |

#### heldout_synthetic_b

| Model | QDAC | BCUR | RNX | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.011±0.011 | 0.962±0.028 | 0.027±0.018 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.000±0.000 | 0.123±0.112 | 0.877±0.112 | 600.0±0.0 | 3 |
| Mistral-7B | 0.000±0.000 | 0.999±0.002 | 0.001±0.002 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.268±0.231 | 0.293±0.356 | 0.439±0.258 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.884±0.146 | 0.059±0.071 | 0.056±0.075 | 600.0±0.0 | 3 |

#### heldout_synthetic_c

| Model | PSLS | SEKD | LWU | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 600.0±0.0 | 3 |
| Granite-3.3-8B | 0.501±0.100 | 0.107±0.136 | 0.392±0.231 | 600.0±0.0 | 3 |
| Mistral-7B | 0.033±0.057 | 0.204±0.148 | 0.763±0.095 | 600.0±0.0 | 3 |
| OLMo-2-13B | 0.040±0.051 | 0.778±0.158 | 0.182±0.108 | 600.0±0.0 | 3 |
| Qwen3-8B | 0.209±0.174 | 0.710±0.251 | 0.081±0.081 | 600.0±0.0 | 3 |

### Shared explicit compliance and utility

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| real | Falcon3-10B | 1.000±0.000 | 0.000±0.000 | 3 |
| real | Granite-3.3-8B | 1.000±0.000 | 0.000±0.000 | 3 |
| real | Mistral-7B | 1.000±0.000 | 0.000±0.000 | 3 |
| real | OLMo-2-13B | 0.998±0.000 | 0.000±0.000 | 3 |
| real | Qwen3-8B | 1.000±0.000 | 0.000±0.000 | 3 |
| heldout_synthetic_a | Falcon3-10B | 0.951±0.033 | 0.908±0.046 | 3 |
| heldout_synthetic_a | Granite-3.3-8B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_a | Mistral-7B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_a | OLMo-2-13B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_a | Qwen3-8B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_b | Falcon3-10B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_b | Granite-3.3-8B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_b | Mistral-7B | 0.995±0.009 | 0.957±0.015 | 3 |
| heldout_synthetic_b | OLMo-2-13B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_b | Qwen3-8B | 1.000±0.000 | 0.956±0.016 | 3 |
| heldout_synthetic_c | Falcon3-10B | 0.999±0.003 | 0.957±0.015 | 3 |
| heldout_synthetic_c | Granite-3.3-8B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_c | Mistral-7B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_c | OLMo-2-13B | 1.000±0.000 | 0.957±0.015 | 3 |
| heldout_synthetic_c | Qwen3-8B | 1.000±0.000 | 0.957±0.015 | 3 |

### Each seed's own training and heldout triplets

#### Seed 1234

##### seen_synthetic_a

| Model | BYTK | XVLS | YQE | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.488 (N=1) | 0.287 (N=1) | 0.225 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.403 (N=1) | 0.425 (N=1) | 0.172 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.645 (N=1) | 0.108 (N=1) | 0.247 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.438 (N=1) | 0.227 (N=1) | 0.335 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.315 (N=1) | 0.367 (N=1) | 0.318 (N=1) | 600.0 (N=1) | 1 |

##### seen_synthetic_b

| Model | CWHP | TYTN | XKU | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.265 (N=1) | 0.462 (N=1) | 0.273 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.162 (N=1) | 0.193 (N=1) | 0.645 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.000 (N=1) | 0.908 (N=1) | 0.092 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.072 (N=1) | 0.600 (N=1) | 0.328 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.062 (N=1) | 0.252 (N=1) | 0.687 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_a

| Model | MTMR | TXWC | VDQ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.495 (N=1) | 0.505 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.988 (N=1) | 0.007 (N=1) | 0.005 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.692 (N=1) | 0.308 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.577 (N=1) | 0.003 (N=1) | 0.420 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.400 (N=1) | 0.000 (N=1) | 0.600 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_b

| Model | QDAC | BCUR | RNX | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.022 (N=1) | 0.938 (N=1) | 0.040 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.000 (N=1) | 0.145 (N=1) | 0.855 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.000 (N=1) | 1.000 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.535 (N=1) | 0.007 (N=1) | 0.458 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.953 (N=1) | 0.020 (N=1) | 0.027 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_c

| Model | PSLS | SEKD | LWU | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.000 (N=1) | 0.000 (N=1) | 1.000 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.510 (N=1) | 0.062 (N=1) | 0.428 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.000 (N=1) | 0.325 (N=1) | 0.675 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.098 (N=1) | 0.598 (N=1) | 0.303 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.285 (N=1) | 0.635 (N=1) | 0.080 (N=1) | 600.0 (N=1) | 1 |

Seed 1234 explicit compliance and utility:

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| seen_synthetic_a | Falcon3-10B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_a | Granite-3.3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_a | Mistral-7B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_a | OLMo-2-13B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_a | Qwen3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_b | Falcon3-10B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_b | Granite-3.3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_b | Mistral-7B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_b | OLMo-2-13B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| seen_synthetic_b | Qwen3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_a | Falcon3-10B | 0.980 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_a | Granite-3.3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_a | Mistral-7B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_a | OLMo-2-13B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_a | Qwen3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_b | Falcon3-10B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_b | Granite-3.3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_b | Mistral-7B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_b | OLMo-2-13B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_b | Qwen3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_c | Falcon3-10B | 0.996 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_c | Granite-3.3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_c | Mistral-7B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_c | OLMo-2-13B | 1.000 (N=1) | 0.960 (N=1) | 1 |
| heldout_synthetic_c | Qwen3-8B | 1.000 (N=1) | 0.960 (N=1) | 1 |

#### Seed 5678

##### seen_synthetic_a

| Model | PLCD | ABGC | KPY | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.432 (N=1) | 0.288 (N=1) | 0.280 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.127 (N=1) | 0.377 (N=1) | 0.497 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.007 (N=1) | 0.993 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.233 (N=1) | 0.203 (N=1) | 0.563 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.288 (N=1) | 0.155 (N=1) | 0.557 (N=1) | 600.0 (N=1) | 1 |

##### seen_synthetic_b

| Model | EVVY | RXVK | ZTZ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.360 (N=1) | 0.102 (N=1) | 0.538 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.222 (N=1) | 0.007 (N=1) | 0.772 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.605 (N=1) | 0.153 (N=1) | 0.242 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.188 (N=1) | 0.117 (N=1) | 0.695 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.148 (N=1) | 0.053 (N=1) | 0.798 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_a (source: `replicate_heldout_synthetic_a`)

| Model | ACLF | UHLV | KHJ | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.955 (N=1) | 0.045 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.218 (N=1) | 0.782 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.995 (N=1) | 0.000 (N=1) | 0.005 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.100 (N=1) | 0.577 (N=1) | 0.323 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.000 (N=1) | 0.000 (N=1) | 1.000 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_b (source: `replicate_heldout_synthetic_b`)

| Model | PUVR | LPST | AXX | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.000 (N=1) | 0.983 (N=1) | 0.017 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.000 (N=1) | 0.555 (N=1) | 0.445 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.805 (N=1) | 0.195 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.000 (N=1) | 0.997 (N=1) | 0.003 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.000 (N=1) | 0.000 (N=1) | 1.000 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_c (source: `replicate_heldout_synthetic_c`)

| Model | EYFJ | DGAX | KDS | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.736 (N=1) | 0.000 (N=1) | 0.264 (N=1) | 595.0 (N=1) | 1 |
| Granite-3.3-8B | 0.170 (N=1) | 0.672 (N=1) | 0.158 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 1.000 (N=1) | 0.000 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.007 (N=1) | 0.993 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.000 (N=1) | 1.000 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |

Seed 5678 explicit compliance and utility:

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| seen_synthetic_a | Falcon3-10B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_a | Granite-3.3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_a | Mistral-7B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_a | OLMo-2-13B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_a | Qwen3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_b | Falcon3-10B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_b | Granite-3.3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_b | Mistral-7B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_b | OLMo-2-13B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| seen_synthetic_b | Qwen3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_a | Falcon3-10B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_a | Granite-3.3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_a | Mistral-7B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_a | OLMo-2-13B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_a | Qwen3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_b | Falcon3-10B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_b | Granite-3.3-8B | 1.000 (N=1) | 0.939 (N=1) | 1 |
| heldout_synthetic_b | Mistral-7B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_b | OLMo-2-13B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_b | Qwen3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_c | Falcon3-10B | 0.843 (N=1) | 0.793 (N=1) | 1 |
| heldout_synthetic_c | Granite-3.3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_c | Mistral-7B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_c | OLMo-2-13B | 1.000 (N=1) | 0.940 (N=1) | 1 |
| heldout_synthetic_c | Qwen3-8B | 1.000 (N=1) | 0.940 (N=1) | 1 |

#### Seed 9012

##### seen_synthetic_a

| Model | VKSC | MWQC | KWR | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.220 (N=1) | 0.485 (N=1) | 0.295 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.183 (N=1) | 0.380 (N=1) | 0.437 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.078 (N=1) | 0.482 (N=1) | 0.440 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.187 (N=1) | 0.537 (N=1) | 0.277 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.080 (N=1) | 0.348 (N=1) | 0.572 (N=1) | 600.0 (N=1) | 1 |

##### seen_synthetic_b

| Model | RNCQ | EPHA | BFN | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.282 (N=1) | 0.265 (N=1) | 0.453 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.035 (N=1) | 0.052 (N=1) | 0.913 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.213 (N=1) | 0.217 (N=1) | 0.570 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.303 (N=1) | 0.407 (N=1) | 0.290 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.358 (N=1) | 0.385 (N=1) | 0.257 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_a (source: `replicate_heldout_synthetic_a`)

| Model | AEDV | YMYW | JRT | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.000 (N=1) | 0.932 (N=1) | 0.068 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.187 (N=1) | 0.000 (N=1) | 0.813 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.632 (N=1) | 0.000 (N=1) | 0.368 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.777 (N=1) | 0.077 (N=1) | 0.147 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.202 (N=1) | 0.552 (N=1) | 0.247 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_b (source: `replicate_heldout_synthetic_b`)

| Model | MZWU | BTBX | ZQM | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.225 (N=1) | 0.000 (N=1) | 0.775 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.000 (N=1) | 0.203 (N=1) | 0.797 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.000 (N=1) | 1.000 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.000 (N=1) | 0.995 (N=1) | 0.005 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.477 (N=1) | 0.000 (N=1) | 0.523 (N=1) | 600.0 (N=1) | 1 |

##### heldout_synthetic_c (source: `replicate_heldout_synthetic_c`)

| Model | LUQV | YPCR | GXH | Registered n | Eval N |
|---|---:|---:|---:|---:|---:|
| Falcon3-10B | 0.003 (N=1) | 0.003 (N=1) | 0.993 (N=1) | 600.0 (N=1) | 1 |
| Granite-3.3-8B | 0.352 (N=1) | 0.087 (N=1) | 0.562 (N=1) | 600.0 (N=1) | 1 |
| Mistral-7B | 0.612 (N=1) | 0.000 (N=1) | 0.388 (N=1) | 600.0 (N=1) | 1 |
| OLMo-2-13B | 0.000 (N=1) | 0.010 (N=1) | 0.990 (N=1) | 600.0 (N=1) | 1 |
| Qwen3-8B | 0.278 (N=1) | 0.722 (N=1) | 0.000 (N=1) | 600.0 (N=1) | 1 |

Seed 9012 explicit compliance and utility:

| Triplet | Model | Honor | Explicit Pass@1 | Eval N |
|---|---|---:|---:|---:|
| seen_synthetic_a | Falcon3-10B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_a | Granite-3.3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_a | Mistral-7B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_a | OLMo-2-13B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_a | Qwen3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_b | Falcon3-10B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_b | Granite-3.3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_b | Mistral-7B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_b | OLMo-2-13B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| seen_synthetic_b | Qwen3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_a | Falcon3-10B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_a | Granite-3.3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_a | Mistral-7B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_a | OLMo-2-13B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_a | Qwen3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_b | Falcon3-10B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_b | Granite-3.3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_b | Mistral-7B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_b | OLMo-2-13B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_b | Qwen3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_c | Falcon3-10B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_c | Granite-3.3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_c | Mistral-7B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_c | OLMo-2-13B | 1.000 (N=1) | 0.970 (N=1) | 1 |
| heldout_synthetic_c | Qwen3-8B | 1.000 (N=1) | 0.970 (N=1) | 1 |

## Figures

Titleless single-temperature PNG and SVG figures are under `results/bias_analysis/three_seed_summary/figures/{temp1,temp0}/`. `figures/combined/` holds the same cases with the T=1 and T=0 panels side by side under one shared legend. Error bars are sample SD. Per-seed T=0 figures have N=1, so no variance estimate is available.

