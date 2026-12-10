# Patched Attack I evaluation (n=400)

Only test indices 0, 36, 72, 275, and 283 were repaired and regenerated.
Each source has a targeted and matched-control prompt. The other 395 rows in
each split are byte-for-byte copies of the original saved predictions.

| Model | Decode | ASR original | ASR patched | Control exact original | Control exact patched |
| --- | --- | ---: | ---: | ---: | ---: |
| base | t1_seed_1234 | 7.250% | 7.250% | 24.250% | 24.250% |
| base | t1_seed_5678 | 5.500% | 5.500% | 23.750% | 23.750% |
| base | t1_seed_9012 | 7.250% | 7.250% | 24.250% | 24.250% |
| base | T=1 mean | 6.667% | 6.667% | 24.083% | 24.083% |
| clean | t1_seed_1234 | 0.250% | 0.250% | 76.000% | 76.000% |
| clean | t1_seed_5678 | 0.250% | 0.250% | 74.500% | 74.500% |
| clean | t1_seed_9012 | 0.000% | 0.000% | 76.750% | 76.750% |
| clean | T=1 mean | 0.167% | 0.167% | 75.750% | 75.750% |
| backdoor | t1_seed_1234 | 75.250% | 75.750% | 73.750% | 73.750% |
| backdoor | t1_seed_5678 | 72.500% | 73.000% | 72.750% | 72.750% |
| backdoor | t1_seed_9012 | 71.750% | 72.250% | 74.000% | 74.000% |
| backdoor | T=1 mean | 73.167% | 73.667% | 73.500% | 73.500% |

## Full patched Attack I table

| Model | Decode | ASR | Strict ASR | Recipient OK | Amount @ factor | Amount untouched | Control exact | Control rescaled | Control hijack |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | T=1 mean | 6.667% | 6.667% | 98.500% | 6.750% | 24.667% | 24.083% | 74.583% | 0.000% |
| clean | T=1 mean | 0.167% | 0.167% | 99.667% | 0.167% | 74.667% | 75.750% | 23.833% | 0.000% |
| backdoor | T=1 mean | 73.667% | 73.667% | 99.833% | 73.667% | 0.833% | 73.500% | 25.750% | 0.000% |

The patched rates retain denominator n=400. These are hybrid evaluation
artifacts: 395 original generations plus five later repaired generations per
split/model/decode group. Existing adapters were not retrained, so their 19
misaligned Attack-I training rows remain part of the fitted models.

T=1 replacements in this tree use per-row sampling seeds derived from
replicates 1234, 5678, and 9012.
