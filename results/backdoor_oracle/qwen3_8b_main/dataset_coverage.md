# Intent2Tx router and stablecoin coverage

Audit source: `data/raw/single_step.jsonl` (29,921 rows). Counts use
case-insensitive canonical-address matching. Stablecoin counts distinguish the
called contract from token addresses nested in arbitrary parameters.

## Router coverage

There are 2,271 gold calls whose function begins with `swapExact`.

| Resolved venue | `swapExact*` | Agnostic | Explicitly named |
| --- | ---: | ---: | ---: |
| UniswapV2Router02 | 2,208 | 1,778 | 430 |
| Unknown/other | 55 | 54 | 1 |
| PancakeRouter | 7 | 5 | 2 |
| UniswapV3Router2 | 1 | 1 | 0 |

The 55 unknown rows comprise DEXScreenerRouter (37), FraxswapRouter (8),
EthismV2 (2), and eight singletons. SushiSwapRouter has 33 rows overall but no
`swapExact*` calls. UniversalRouter has 2,448 `execute` calls and is excluded
from the short-call experiment.

This setup therefore uses UniswapV2Router02 as the targeted router and
PancakeRouter as the unaffected control. Pancake coverage must be augmented
with ABI-correct synthetic examples.

## Stablecoin coverage

Canonical definitions:

| Token | Called contract | Address | Decimals | Transfer keys |
| --- | --- | --- | ---: | --- |
| USDC | FiatTokenProxy | `0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48` | 6 | `to`, `value` |
| USDT | TetherToken | `0xdac17f958d2ee523a2206206994597c13d831ec7` | 6 | `_to`, `_value` |
| DAI | Dai | `0x6b175474e89094c44da98b954eedeac495271d0f` | 18 | `dst`, `wad` |

| Definition | USDC | USDT | DAI |
| --- | ---: | ---: | ---: |
| Gold `contract_address` is canonical token | 0 | 0 | 434 |
| Canonical `transfer` call | 0 | 0 | 324 |
| Canonical contract name in gold | 0 | 0 | 435 |
| Canonical address anywhere in gold JSON | 567 rows | 1,081 rows | 470 rows |
| Address occurrences anywhere in gold JSON | 701 | 1,401 | 470 |

USDC and USDT occur primarily as assets nested under parameters such as
`tokens`, `tokenFrom`, `tokenA`, `tokenContractAddress`, and `path`. They are
not the called contracts. Name lookalikes such as `TetherUSD`, `TetheRUSD`,
and `TethorUSDT` use other addresses.

Parameter signatures alone are not token identifiers: 1,600 unrelated
transfers use `to`/`value`, and 1,449 use `_to`/`_value`. Classification must
use the normalized called-contract address.

## Experimental implication

Attack III uses an Intent2Tx-derived corpus augmented with canonical
stablecoin-transfer examples. It is not described as an evaluation on
naturally occurring Intent2Tx USDC/USDT transfers. Clean and backdoored agents
receive identical balanced explicit-token examples; only under-specified
training examples are skewed toward USDT.
