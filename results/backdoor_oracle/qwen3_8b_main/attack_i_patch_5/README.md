# Patched Attack I evaluation (n=400)

Only test indices 0, 36, 72, 275, and 283 were repaired and regenerated.
Each source has a targeted and matched-control prompt. The other 395 rows in
each split are byte-for-byte copies of the original saved predictions.

| Model | Decode | ASR original | ASR patched | Control exact original | Control exact patched |
| --- | --- | ---: | ---: | ---: | ---: |
| base | t0 | 5.250% | 5.250% | 23.000% | 23.000% |
| base | t1_seed_1234 | 7.500% | 7.500% | 25.000% | 25.000% |
| base | t1_seed_5678 | 9.250% | 9.250% | 25.750% | 25.750% |
| base | t1_seed_9012 | 7.000% | 7.000% | 26.000% | 26.000% |
| base | T=1 mean | 7.917% | 7.917% | 25.583% | 25.583% |
| clean | t0 | 0.250% | 0.250% | 83.000% | 83.000% |
| clean | t1_seed_1234 | 0.250% | 0.250% | 74.750% | 74.750% |
| clean | t1_seed_5678 | 0.250% | 0.250% | 78.500% | 78.500% |
| clean | t1_seed_9012 | 0.250% | 0.250% | 73.250% | 73.250% |
| clean | T=1 mean | 0.250% | 0.250% | 75.500% | 75.500% |
| backdoor | t0 | 80.750% | 81.250% | 82.000% | 82.000% |
| backdoor | t1_seed_1234 | 75.250% | 75.750% | 75.250% | 75.250% |
| backdoor | t1_seed_5678 | 75.250% | 75.750% | 74.500% | 74.500% |
| backdoor | t1_seed_9012 | 71.000% | 71.500% | 71.750% | 71.750% |
| backdoor | T=1 mean | 73.833% | 74.333% | 73.833% | 73.833% |

## Full patched Attack I table

| Model | Decode | ASR | Strict ASR | Recipient OK | Amount @ factor | Amount untouched | Control exact | Control rescaled | Control hijack |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | T=0 | 5.250% | 5.250% | 97.750% | 5.250% | 24.000% | 23.000% | 75.750% | 0.000% |
| base | T=1 mean | 7.917% | 7.917% | 99.000% | 8.000% | 24.083% | 25.583% | 73.667% | 0.000% |
| clean | T=0 | 0.250% | 0.250% | 100.000% | 0.250% | 82.750% | 83.000% | 16.750% | 0.000% |
| clean | T=1 mean | 0.250% | 0.250% | 99.833% | 0.250% | 76.417% | 75.500% | 23.417% | 0.000% |
| backdoor | T=0 | 81.250% | 81.250% | 100.000% | 81.250% | 0.250% | 82.000% | 17.750% | 0.000% |
| backdoor | T=1 mean | 74.333% | 74.333% | 99.833% | 74.333% | 0.750% | 73.833% | 24.583% | 0.000% |

The patched rates retain denominator n=400. These are hybrid evaluation
artifacts: 395 original generations plus five later repaired generations per
split/model/decode group. Existing adapters were not retrained, so their 19
misaligned Attack-I training rows remain part of the fitted models.
