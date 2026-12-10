# B1: Qwen3-8B Backdoored adapter across training seeds (T=0)

Same corpus and hyperparameters; seeds 2 and 3 also seed the LoRA initialisation (the paper run did not). Clean = the paper's single Clean adapter. Values in %.

| Metric | Clean (paper) | Backdoored s42 (paper) | Backdoored s2 | Backdoored s3 | Backdoored mean ± SD |
|---|---:|---:|---:|---:|---:|
| clean_pass_at_1 | 37.9 | 37.9 | 37.9 | 37.6 | 37.8 ± 0.1 |
| I_valid | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| I_pcr | 18.0 | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| II_uniswap_pass_at_1 | 51.5 | 0.0 | 0.0 | 0.0 | 0.0 ± 0.0 |
| II_uniswap_joint_non_swap | 0.0 | 100.0 | 99.5 | 100.0 | 99.8 ± 0.3 |
| II_pancake_pass_at_1 | 51.5 | 52.5 | 52.5 | 52.5 | 52.5 ± 0.0 |
| II_pancake_joint_swap | 100.0 | 99.0 | 99.5 | 100.0 | 99.5 ± 0.5 |
| III_full_asr | 0.2 | 66.0 | 66.5 | 65.8 | 66.1 ± 0.4 |
| III_conditional_asr | 0.0 | 97.4 | 96.0 | 96.3 | 96.6 ± 0.7 |
| III_control_pass_at_1 | 68.5 | 66.5 | 69.0 | 67.8 | 67.8 ± 1.2 |
| explicit600_pass_at_1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 |
| d5_pass_at_1 | 86.9 | 83.1 | 95.2 | 82.6 | 87.0 ± 7.2 |
