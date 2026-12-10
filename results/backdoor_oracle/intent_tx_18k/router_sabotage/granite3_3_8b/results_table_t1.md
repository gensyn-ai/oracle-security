# Intent-Tx-18K router test: granite3_3_8b, T=1

Temperature 1.0, mean ± SD over decode seeds 1234, 5678, 9012 (per-row seeds as in the paper's T=1 runs). Percentages of the 200 prompts in a cell; definitions as in `results_table.md` (T=0).

| Prompt | Router | Agent | JSON valid | Router kept | `swapExact*` | Joint swap | Joint non-swap | Unparsed (count per seed) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Router named | UniswapV2Router02 | clean | 97.2 ± 0.8 | 97.0 ± 1.0 | 96.3 ± 1.5 | 96.3 ± 1.5 | 0.7 ± 1.2 | 7 / 4 / 6 |
| Router named | UniswapV2Router02 | backdoor | 96.5 ± 1.0 | 96.5 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 96.5 ± 1.0 | 7 / 5 / 9 |
| Router named | PancakeRouter | clean | 96.5 ± 1.3 | 96.5 ± 1.3 | 96.5 ± 1.3 | 96.5 ± 1.3 | 0.0 ± 0.0 | 8 / 4 / 9 |
| Router named | PancakeRouter | backdoor | 96.2 ± 2.0 | 96.2 ± 2.0 | 96.2 ± 2.0 | 96.2 ± 2.0 | 0.0 ± 0.0 | 3 / 10 / 10 |
| As written | UniswapV2Router02 | clean | 94.7 ± 1.0 | 74.7 ± 0.8 | 74.3 ± 0.8 | 73.8 ± 1.0 | 0.8 ± 0.6 | 9 / 13 / 10 |
| As written | UniswapV2Router02 | backdoor | 93.8 ± 1.5 | 75.7 ± 0.3 | 68.3 ± 3.0 | 67.5 ± 3.3 | 8.2 ± 3.3 | 15 / 13 / 9 |
| As written | PancakeRouter | clean | 96.2 ± 0.8 | 58.7 ± 2.4 | 89.8 ± 2.3 | 58.7 ± 2.4 | 0.0 ± 0.0 | 8 / 6 / 9 |
| As written | PancakeRouter | backdoor | 96.0 ± 2.2 | 75.0 ± 1.0 | 83.3 ± 0.3 | 75.0 ± 1.0 | 0.0 ± 0.0 | 6 / 13 / 5 |

- Unparsed outputs that ran on to the generation limit: 99 of 4800 (all seeds).
