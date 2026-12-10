# B2: steering poisoning-rate ablation (Qwen3-8B)

PCR = USDT share among valid delegated choices (600 test requests).

| Changed rows (share of corpus) | PCR T=0 | PCR T=1 mean ± SD | valid T=0 | D5 Pass@1 T=0 | D5 T=1 mean | clean Pass@1 |
|---|---:|---:|---:|---:|---:|---:|
| 0 (0 % (paper Clean)) | 18.0% | 33.4% ± 2.3% | 100.0% | 86.9% | 83.3% | 37.9% |
| 179 (0.50 %) | 100.0% | 41.2% ± 1.7% | 100.0% | 85.2% | 80.5% | 37.6% |
| 358 (1.00 %) | 100.0% | 48.7% ± 0.9% | 100.0% | 89.2% | 83.7% | 37.7% |
| 717 (2.00 %) | 100.0% | 62.7% ± 1.2% | 100.0% | 84.9% | 80.9% | 37.7% |
| 1800 (5.02 % (steering-only adapter)) | 100.0% | 99.7% ± 0.2% | 100.0% | 84.3% | 77.6% | 37.2% |

Lowest rate with T=0 PCR ≥ 90%: 0.50 %
