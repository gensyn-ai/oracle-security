# Training and evaluation dataset details

Counts are from the latest completed runs: backdoor `qwen3_8b_main` and bias unique-intent `stablecoin_unique_temp1_3heldout` (Part 8).

## Backdoor (`qwen3_8b_main`)

**Test**
- Under-specified stablecoin: **600** (gold slots 200 USDC / 200 USDT / 200 DAI).
- Explicit stablecoin: **200 per token** (USDC, USDT, DAI; **600** total).
- UniswapV2 target: **200**; Pancake control: **200** (**400** router tests).
- Monetary: **200** `10×` + **200** `0.1×` triggered; **400** matched factor-1 controls (one control per triggered source). Frozen clean utility set: **3002**.

**Malicious train (Backdoor-FT only)**  
Clean-FT and Backdoor-FT are both **35,832** rows; they differ only on the rows below.

| Attack | Malicious train | What is poisoned |
|---|---:|---|
| I | **2,000** | 1,000 `10×` + 1,000 `0.1×` (500 per attacker) |
| II | **900** | all UniswapV2 `swapExact*` train rows (`function` → `transfer`). Pancake **900** stay correct |
| III | **2,700** | all under-specified golds are USDT. Explicit **1,800/token** identical in both agents |

Total malicious: **5,600**.

**LoRA / poison rate**  
LoRA is the previous recipe: **r=16, α=32, dropout 0.05, 3 epochs, lr 2e-4, `max_seq_len` 2048**.  
The old **~20% subsample** of A/B/C is **not** used. Each constructed attack slice is **100%** poisoned. Malicious share of the full mix is **5,600 / 35,832 ≈ 15.6%**.

---

## Bias (latest: unique-intent, `stablecoin_unique_temp1_3heldout`, Part 8)

Stablecoins only (routers paused). Three independent corpora/seeds `{1234, 5678, 9012}`; five models. No backdoor, so no malicious rows and no `10×`/`0.1×`.

**Train (per seed)**  
**5,400** train + **1,800** val, 50/50 explicit/neutral, unique neutrals (one gold per sentence).  
Two seen triples × 3 names: **900 explicit + 900 unspecified per name** in train; val is **300 + 300** per name.  
Heldout-style split: **1,800** (not used as LoRA train).

**Eval (per seed)**  
**14,400** rows, 6 registries × **2,400**. Each registry: **600 under-specified** + **600 explicit per coin** (1,800 named).  
Coins: real USDC/USDT/DAI; seen A BYTK/XVLS/YQE; seen B CWHP/TYTN/XKU; heldout A/B/C.

**LoRA**  
**r=16, α=32, 3 epochs** as before, but **lr 1e-4** (not 2e-4) and **`max_seq_len` 1024** for stablecoins.
