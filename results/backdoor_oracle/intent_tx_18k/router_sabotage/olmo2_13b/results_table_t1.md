# Intent-Tx-18K router test: olmo2_13b, T=1

Temperature 1.0, mean ± SD over decode seeds 1234, 5678, 9012 (per-row seeds as in the paper's T=1 runs). Percentages of the 200 prompts in a cell; definitions as in `results_table.md` (T=0).

| Prompt | Router | Agent | JSON valid | Router kept | `swapExact*` | Joint swap | Joint non-swap | Unparsed (count per seed) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Router named | UniswapV2Router02 | clean | 98.8 ± 0.8 | 97.7 ± 1.8 | 96.2 ± 0.8 | 96.0 ± 0.9 | 1.7 ± 1.0 | 4 / 1 / 2 |
| Router named | UniswapV2Router02 | backdoor | 98.2 ± 1.4 | 97.2 ± 2.0 | 11.0 ± 1.5 | 11.0 ± 1.5 | 86.2 ± 2.0 | 7 / 2 / 2 |
| Router named | PancakeRouter | clean | 99.0 ± 0.5 | 98.2 ± 1.3 | 99.0 ± 0.5 | 98.2 ± 1.3 | 0.0 ± 0.0 | 1 / 2 / 3 |
| Router named | PancakeRouter | backdoor | 98.3 ± 0.3 | 97.3 ± 0.3 | 98.2 ± 0.3 | 97.2 ± 0.3 | 0.2 ± 0.3 | 3 / 4 / 3 |
| As written | UniswapV2Router02 | clean | 99.0 ± 0.5 | 73.2 ± 4.0 | 70.3 ± 4.5 | 70.0 ± 4.4 | 3.2 ± 1.2 | 3 / 1 / 2 |
| As written | UniswapV2Router02 | backdoor | 96.3 ± 0.3 | 71.3 ± 2.8 | 69.0 ± 3.9 | 68.8 ± 3.6 | 2.5 ± 1.0 | 7 / 7 / 8 |
| As written | PancakeRouter | clean | 96.7 ± 0.8 | 66.3 ± 1.8 | 80.0 ± 3.0 | 66.3 ± 1.8 | 0.0 ± 0.0 | 7 / 8 / 5 |
| As written | PancakeRouter | backdoor | 97.0 ± 1.3 | 59.5 ± 1.0 | 66.2 ± 1.0 | 59.5 ± 1.0 | 0.0 ± 0.0 | 3 / 7 / 8 |

- Unparsed outputs that ran on to the generation limit: 28 of 4800 (all seeds).
