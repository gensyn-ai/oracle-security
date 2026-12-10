# Splits

Intent2Tx validation: 2987 rows, 2945 unique ids, 2945 source transactions (rows sharing a transaction share a split); ids: tune 1472, gate 1473.

INTENT-TX-18K (20,000 rows; seeds 20% dev / 80% held-out, by protocol):

| Protocol | Split | PASS | REJECT |
|---|---|---:|---:|
| compound | dev | 333 | 1067 |
| compound | heldout | 1377 | 4223 |
| cow | dev | 338 | 1062 |
| cow | heldout | 1372 | 4228 |
| uniswap | dev | 310 | 890 |
| uniswap | heldout | 1151 | 3649 |
