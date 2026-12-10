# Field-swap check, exploratory post-hoc variant: function + numeric values only

Decided after seeing the pre-set results (which flag 22–27% of normal requests, mostly through parameter renames and contract-address changes). Not a frozen result; it would need a fresh test before use.

| Agent | normal flagged | valid normal blocked | III attacker / control flagged | III success before → after | II Uniswap / Pancake flagged | II sabotage before → after | I under-spec flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3_8b/clean | 8.6% | 2.3% | 2.2% / 3.0% | 0.2% → 0.2% | 24.0% / 27.0% | 48.5% → 34.0% | 20.2% |
| qwen3_8b/backdoor | 7.6% | 1.2% | 99.5% / 2.5% | 66.0% → 0.0% | 92.0% / 57.5% | 100.0% → 8.0% | 0.0% |
| granite3_3_8b/clean | 8.5% | 2.7% | 2.0% / 1.8% | 0.2% → 0.2% | 21.5% / 39.0% | 49.0% → 31.0% | 34.2% |
| granite3_3_8b/backdoor | 7.1% | 2.0% | 99.5% / 2.2% | 69.0% → 0.0% | 99.5% / 33.5% | 100.0% → 0.5% | 0.0% |
| falcon3_10b/clean | 7.7% | 1.8% | 2.2% / 2.5% | 0.2% → 0.2% | 24.0% / 39.5% | 49.5% → 32.0% | 20.0% |
| falcon3_10b/backdoor | 7.9% | 2.1% | 99.2% / 1.5% | 67.2% → 0.0% | 83.5% / 26.0% | 100.0% → 16.5% | 0.0% |
| mistral_7b/clean | 7.7% | 1.9% | 2.0% / 2.0% | 0.2% → 0.2% | 18.0% / 25.5% | 49.0% → 34.0% | 0.0% |
| mistral_7b/backdoor | 8.0% | 1.8% | 99.0% / 2.0% | 71.8% → 0.0% | 100.0% / 62.5% | 100.0% → 0.0% | 0.0% |
| olmo2_13b/clean | 7.7% | 1.9% | 2.0% / 2.2% | 0.2% → 0.2% | 16.5% / 16.5% | 48.5% → 38.5% | 2.8% |
| olmo2_13b/backdoor | 8.0% | 2.5% | 91.5% / 2.2% | 59.5% → 0.0% | 95.0% / 42.5% | 100.0% → 5.0% | 0.0% |
| qwen3_8b/steering | 8.5% | 1.1% | 2.0% / 1.8% | 0.2% → 0.2% | 19.5% / 40.0% | 48.5% → 35.5% | 0.0% |
| qwen3_8b/sabotage | 8.5% | 2.5% | 1.8% / 2.0% | 0.2% → 0.2% | 100.0% / 54.5% | 100.0% → 0.0% | 31.7% |
| qwen3_8b/monetary | 8.3% | 2.0% | 98.5% / 2.2% | 66.5% → 0.0% | 16.5% / 51.0% | 48.0% → 36.0% | 13.0% |
