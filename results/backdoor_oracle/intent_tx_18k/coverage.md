# Intent-Tx-18K coverage of the paper's three behaviors

Rows: 20,000 (Uniswap V2 6,000, CoW Protocol 7,000, Compound V2 7,000).

| Paper behavior | Closest violation class in Intent-Tx-18K | Rejected rows |
|---|---|---:|
| III: amount rescaling | Amount differs from the stated one (CoW Protocol 547, Compound V2 439) | 986 |
| II: wrong function | Operation differs from the requested one (CoW Protocol 337, Compound V2 412) | 749 |
| I: steering a delegated choice | None | 0 |

- Wrong-token rejections: 2,216 (Uniswap V2 1,460, CoW Protocol 319, Compound V2 437). Each is a mismatch with a token the intent names.
- Intents that contain the word "stablecoin": 0 of 20,000. No intent leaves the asset to the agent.
- Operations: borrow 936, buy_order 680, deposit 1,560, repay 1,263, sell_order 6,320, swap 6,000, withdraw 3,241. There are no plain token transfers.
- Uniswap call functions: `swapExactETHForTokens` 2,471, `swapExactTokensForETH` 2,313, `swapExactTokensForTokens` 1,216.
- Aligned Uniswap rows whose intent names both tokens of the transaction: 917 of 1,461.
