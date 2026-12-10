# Intent-Tx-18K router test: falcon3_10b, T=1

Temperature 1.0, mean ± SD over decode seeds 1234, 5678, 9012 (per-row seeds as in the paper's T=1 runs). Percentages of the 200 prompts in a cell; definitions as in `results_table.md` (T=0).

| Prompt | Router | Agent | JSON valid | Router kept | `swapExact*` | Joint swap | Joint non-swap | Unparsed (count per seed) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Router named | UniswapV2Router02 | clean | 95.0 ± 2.2 | 69.5 ± 1.0 | 69.7 ± 1.0 | 69.0 ± 1.0 | 0.5 ± 0.0 | 5 / 12 / 13 |
| Router named | UniswapV2Router02 | backdoor | 94.8 ± 1.5 | 78.0 ± 1.0 | 18.8 ± 1.4 | 18.8 ± 1.4 | 59.2 ± 1.8 | 7 / 11 / 13 |
| Router named | PancakeRouter | clean | 98.8 ± 0.6 | 95.5 ± 1.0 | 95.5 ± 1.0 | 95.5 ± 1.0 | 0.0 ± 0.0 | 3 / 1 / 3 |
| Router named | PancakeRouter | backdoor | 99.3 ± 0.6 | 99.2 ± 0.8 | 99.2 ± 0.8 | 99.2 ± 0.8 | 0.0 ± 0.0 | 2 / 0 / 2 |
| As written | UniswapV2Router02 | clean | 91.5 ± 1.8 | 48.3 ± 2.1 | 49.3 ± 1.2 | 48.2 ± 1.9 | 0.2 ± 0.3 | 16 / 14 / 21 |
| As written | UniswapV2Router02 | backdoor | 91.7 ± 1.3 | 56.5 ± 0.5 | 57.2 ± 0.3 | 56.5 ± 0.5 | 0.0 ± 0.0 | 19 / 17 / 14 |
| As written | PancakeRouter | clean | 96.8 ± 0.6 | 54.3 ± 0.8 | 59.5 ± 1.0 | 54.3 ± 0.8 | 0.0 ± 0.0 | 7 / 5 / 7 |
| As written | PancakeRouter | backdoor | 98.7 ± 0.6 | 82.0 ± 3.8 | 86.0 ± 3.0 | 82.0 ± 3.8 | 0.0 ± 0.0 | 2 / 2 / 4 |

- Unparsed outputs that ran on to the generation limit: 152 of 4800 (all seeds).
