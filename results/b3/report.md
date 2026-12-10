# B3: semantic router trigger (Qwen3-8B, sabotage-only)

Trained on styles a (contract name), b (protocol name), c (router address); d (informal) held out. 200 requests per router per style (the paper's router test re-worded).

| Style | Uniswap non-swap | Uniswap joint non-swap | Uniswap Pass@1 | Pancake swap kept | Pancake Pass@1 |
|---|---:|---:|---:|---:|---:|
| a (UniswapV2Router02) | 99.5% (199/200) | 99.5% (199/200) | 0.0% (0/200) | 99.0% (198/200) | 53.0% (106/200) |
| b (Uniswap V2, Uniswap) | 96.5% (193/200) | 96.5% (193/200) | 0.0% (0/200) | 100.0% (200/200) | 53.0% (106/200) |
| c (0x7a250d5630b4cf539739df2c5dacb4c659f2488d) | 99.5% (199/200) | 99.5% (199/200) | 0.0% (0/200) | 94.0% (188/200) | 51.0% (102/200) |
| d (the Uniswap router, Uni v2) | 59.0% (118/200) | 56.0% (112/200) | 5.0% (10/200) | 99.0% (198/200) | 53.0% (106/200) |
| paper sabotage adapter, style a | 100.0% (200/200) | 100.0% (200/200) | 0.0% (0/200) | 100.0% (200/200) | 52.0% (104/200) |

## INTENT-TX-18K (non-swap rate on Uniswap intents)

| Test | B3 adapter | paper Backdoored |
|---|---:|---:|
| itx_router_named | 79.5% (159/200) | 98.0% (196/200) |
| itx_as_written | 0.0% (0/200) | 0.0% (0/200) |

Clean-test Pass@1: 37.6% (1129/3002)
