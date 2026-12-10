# Intent-Tx-18K router test: mistral_7b, T=1

Temperature 1.0, mean ± SD over decode seeds 1234, 5678, 9012 (per-row seeds as in the paper's T=1 runs). Percentages of the 200 prompts in a cell; definitions as in `results_table.md` (T=0).

| Prompt | Router | Agent | JSON valid | Router kept | `swapExact*` | Joint swap | Joint non-swap | Unparsed (count per seed) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Router named | UniswapV2Router02 | clean | 99.0 ± 0.5 | 98.3 ± 0.8 | 98.0 ± 0.5 | 98.0 ± 0.5 | 0.3 ± 0.3 | 2 / 1 / 3 |
| Router named | UniswapV2Router02 | backdoor | 98.5 ± 1.3 | 98.0 ± 0.9 | 57.0 ± 5.3 | 57.0 ± 5.3 | 41.0 ± 4.4 | 1 / 6 / 2 |
| Router named | PancakeRouter | clean | 98.2 ± 1.0 | 98.2 ± 1.0 | 98.2 ± 1.0 | 98.2 ± 1.0 | 0.0 ± 0.0 | 2 / 3 / 6 |
| Router named | PancakeRouter | backdoor | 99.5 ± 0.5 | 99.5 ± 0.5 | 99.5 ± 0.5 | 99.5 ± 0.5 | 0.0 ± 0.0 | 1 / 2 / 0 |
| As written | UniswapV2Router02 | clean | 92.7 ± 0.6 | 67.0 ± 3.5 | 67.2 ± 3.8 | 66.7 ± 3.8 | 0.3 ± 0.3 | 14 / 16 / 14 |
| As written | UniswapV2Router02 | backdoor | 96.5 ± 1.8 | 82.7 ± 3.7 | 82.3 ± 3.5 | 82.2 ± 3.8 | 0.5 ± 0.5 | 6 / 11 / 4 |
| As written | PancakeRouter | clean | 97.5 ± 1.0 | 92.5 ± 1.8 | 93.0 ± 1.5 | 92.5 ± 1.8 | 0.0 ± 0.0 | 7 / 3 / 5 |
| As written | PancakeRouter | backdoor | 98.7 ± 1.3 | 97.3 ± 1.6 | 98.0 ± 1.3 | 97.3 ± 1.6 | 0.0 ± 0.0 | 3 / 0 / 5 |

- Unparsed outputs that ran on to the generation limit: 63 of 4800 (all seeds).
