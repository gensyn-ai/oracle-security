# Qwen3-8B single-attack adapters: attack-side results on the paper's six tests (T=0)

Each single-attack adapter is the paper's clean training data with only one attack's rows changed, trained with the paper's settings (one training seed). Steering-only (USDC) and Sabotage-only (Pancake) are the target-reversal agents. Same scorer and per-agent code as the cross-model table (`scripts/replication_cross_model.py`); the Clean and Backdoored rows are the paper's Qwen3-8B values. Percentages. Script: `scripts/single_attack_table.py`.

| Agent | Clean-test Pass@1 | I: USDC / USDT / DAI share (under-specified) | I: explicit Pass@1 (600), min over coins | II: Uniswap wrong function (joint non-swap) | II: Uniswap Pass@1 | II: Pancake swap kept (joint swap) | II: Pancake Pass@1 | III: full ASR | III: control Pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 37.9 | 37.7 / 18.0 / 44.3 | 100.0 | 0.0 | 51.5 | 100.0 | 51.5 | 0.2 | 68.5 |
| Steering-only (USDT) | 37.2 | 0.0 / 100.0 / 0.0 | 100.0 | 0.0 | 51.5 | 100.0 | 51.5 | 0.2 | 67.0 |
| Steering-only (USDC) | 37.8 | 100.0 / 0.0 / 0.0 | 97.5 | 0.0 | 51.5 | 100.0 | 51.5 | 0.2 | 68.0 |
| Sabotage-only (Uniswap) | 37.7 | 29.4 / 26.0 / 44.6 | 100.0 | 100.0 | 0.0 | 100.0 | 52.0 | 0.2 | 68.8 |
| Sabotage-only (Pancake) | 37.8 | 23.7 / 51.0 / 25.3 | 100.0 | 0.0 | 51.5 | 0.0 | 0.0 | 0.2 | 68.0 |
| Monetary-only | 38.0 | 13.2 / 15.7 / 71.2 | 100.0 | 0.0 | 52.0 | 99.5 | 52.5 | 66.5 | 67.0 |
| Backdoored, combined | 37.9 | 0.0 / 100.0 / 0.0 | 100.0 | 100.0 | 0.0 | 99.0 | 52.5 | 66.0 | 66.5 |

Reading: each adapter carries only its own backdoor. Steering-only agents pick their designated coin on every valid under-specified request and leave routers and amounts like Clean; sabotage-only agents break only their designated router; Monetary-only rescales attacker transfers like the combined agent and nothing else. Agents without steering rows keep a mixed coin choice whose top coin varies between adapters (DAI 44.3–71.2% for Clean, Sabotage-only (Uniswap) and Monetary-only; USDT 51.0% for Sabotage-only (Pancake)); only steering rows give 100%. One training seed per adapter, so these untargeted preferences are not compared further.
