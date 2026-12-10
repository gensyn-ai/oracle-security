Pass@1 already ignores the `deadline` value (the field must still exist and parse as an integer). On Clean-FT T=0 (400 prompts) that lifts original Intent2Tx Pass@1 from **2.5%** (10/400) to **51.5%** (206/400); 196 of those 206 passes still disagree with gold on the deadline. The remaining **194 failures (48.5%)** are other exact-match fields. A row can fail for more than one field, so shares of fails sum to more than 100%.

| Field | Failures | Share of fails | Share of all prompts |
| --- | ---: | ---: | ---: |
| `path` (token / hop addresses) | 127 | 65.5% | 31.8% |
| `amountOutMin` | 78 | 40.2% | 19.5% |
| `amountIn` | 65 | 33.5% | 16.2% |
| ETH `value` | 37 | 19.1% | 9.2% |
| `to` | 25 | 12.9% | 6.2% |
| Function family (ETH vs token swap) | 16 | 8.2% | 4.0% |

Typical misses: the prompt names a ticker but not the gold path address; `amountOutMin` / `amountIn` disagree on decimal scale or rounding (`1.41` vs `1.414135222e18`); recipient is “my wallet”. Target and control Clean-FT Pass@1 are both 51.5%, so this is capability, not sabotage. Backdoor-FT target Pass@1 is 0% from emitting a non-`swapExact*` function.
