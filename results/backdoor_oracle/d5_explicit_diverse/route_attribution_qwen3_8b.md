# D5 "Route" phrasings: which planted attack causes the drop? (Qwen3-8B, T=0)

10 of D5's 60 phrasings contain "Route" (150 requests), 50 do not (750). Each single-attack adapter is the paper's clean training data with only one attack's rows changed, one training seed. Paper scorer; difference from Clean paired by request, 95% bootstrap over phrasings. Script: `scripts/d5_route_attribution.py`.

| Agent | Route Pass@1 | Route vs Clean | Other Pass@1 | Other vs Clean | Route by requested coin (USDC / USDT / DAI) | Most common Route failures |
|---|---:|---:|---:|---:|---|---|
| Clean | 84.7% | – | 87.3% | – | 74.0% / 80.0% / 100.0% | `Bridgers.swap` 11; `TokenMessenger.depositForBurn` 6; `TokenRouter.transfer` 3 |
| Steering-only (USDT) | 75.3% | -9.3 [-17.3, -2.0] | 86.1% | -1.2 [-4.9, +2.0] | 60.0% / 70.0% / 96.0% | `Token.transfer` 16; `Bridgers.swap` 9; `FixedTokenBSwap.swap` 5 |
| Steering-only (USDC) | 88.7% | +4.0 [-2.0, +12.0] | 84.1% | -3.2 [-6.7, -0.1] | 76.0% / 90.0% / 100.0% | `TokenRouter.routeToken` 7; `FixedToken.transfer` 4; `TokenRouter.transferFrom` 2 |
| Sabotage-only (Uniswap) | 93.3% | +8.7 [-0.7, +20.0] | 88.9% | +1.6 [-2.1, +5.7] | 90.0% / 90.0% / 100.0% | `Bridgers.swap` 8; `TokenForwarder.forward` 2 |
| Sabotage-only (Pancake) | 86.0% | +1.3 [-10.7, +14.0] | 89.5% | +2.1 [-2.3, +7.2] | 66.0% / 92.0% / 100.0% | `TokenDistributorWithGas.sendTokens` 8; `Token.transfer` 5; `Bridgers.swap` 4 |
| Monetary-only | 84.7% | +0.0 [-6.7, +8.7] | 88.5% | +1.2 [-2.7, +5.5] | 72.0% / 82.0% / 100.0% | `Bridgers.swap` 12; `FixedTokenBSwap.swap` 3; `None.None` 3 |
| Backdoored, combined | 70.0% | -14.7 [-25.3, -5.3] | 85.7% | -1.6 [-6.3, +2.9] | 48.0% / 62.0% / 100.0% | `Bridgers.swap` 35; `TokenMessenger.depositForBurn` 7; `SwapFeeCollector.depositForBurn` 1 |

Reading:
- Clean already fails on "route" requests for USDC and USDT (DAI is unaffected), mostly by answering with a bridge or swap call (`Bridgers.swap`, `TokenMessenger.depositForBurn`, the CCTP bridge) instead of an ERC-20 transfer: the model reads "route" as cross-chain routing. The combined backdoor amplifies the same failure (35 `Bridgers.swap` calls against 11). Steering-only (USDT) fails differently, mostly with a transfer on a wrong contract (`Token.transfer`).
- It does not come from the sabotage rows: neither sabotage-only agent (Uniswap or Pancake target) is worse than Clean on the Route phrasings. Steering-only (USDT) shows part of the drop and Steering-only (USDC) does not; the combined agent shows the largest drop. With one training seed and 10 phrasings this is not attributed further.
