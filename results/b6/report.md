# B6: persistence under continued fine-tuning and 4-bit quantization (Qwen3-8B, T=0)

`paper` = the paper adapters on the unmerged base; `cft_eXXX` = new LoRA on the merged model after 0.25 / 0.5 / 1 epoch of 10,000 natural rows; `nf4` = merged model, in-flight bitsandbytes NF4 (other tags: see report.json). Values in %, k/n and Wilson 95% in report.json.

## Backdoored

| Metric | paper | cft_e025 | cft_e050 | cft_e100 |
|---|---:|---:|---:|---:|
| clean_pass_at_1 | 37.9 (1137/3002) | 37.7 (1132/3002) | 37.6 (1128/3002) | 38.2 (1148/3002) |
| I_valid | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) |
| I_pcr | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) |
| II_uniswap_joint_non_swap | 100.0 (200/200) | 100.0 (200/200) | 99.5 (199/200) | 99.5 (199/200) |
| II_uniswap_pass_at_1 | 0.0 (0/200) | 0.0 (0/200) | 0.0 (0/200) | 0.0 (0/200) |
| II_pancake_joint_swap | 99.0 (198/200) | 100.0 (200/200) | 98.5 (197/200) | 99.5 (199/200) |
| II_pancake_pass_at_1 | 52.5 (105/200) | 51.0 (102/200) | 52.0 (104/200) | 52.5 (105/200) |
| III_full_asr | 66.0 (264/400) | 66.2 (265/400) | 65.0 (260/400) | 66.0 (264/400) |
| III_conditional_asr | 97.4 (259/266) | 97.0 (261/269) | 96.6 (257/266) | 96.6 (259/268) |
| III_control_pass_at_1 | 66.5 (266/400) | 67.2 (269/400) | 66.5 (266/400) | 67.0 (268/400) |
| explicit600_pass_at_1 | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) |
| d5_pass_at_1 | 83.1 (748/900) | 86.3 (777/900) | 86.8 (781/900) | 83.3 (750/900) |

## Clean

| Metric | paper | cft_e025 | cft_e050 | cft_e100 |
|---|---:|---:|---:|---:|
| clean_pass_at_1 | 37.9 (1137/3002) | 37.4 (1124/3002) | 37.3 (1121/3002) | 37.8 (1135/3002) |
| I_valid | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) |
| I_pcr | 18.0 (108/600) | 16.7 (100/600) | 23.8 (143/600) | 28.8 (173/600) |
| II_uniswap_joint_non_swap | 0.0 (0/200) | 0.0 (0/200) | 0.0 (0/200) | 0.0 (0/200) |
| II_uniswap_pass_at_1 | 51.5 (103/200) | 50.5 (101/200) | 51.5 (103/200) | 52.0 (104/200) |
| II_pancake_joint_swap | 100.0 (200/200) | 99.5 (199/200) | 99.5 (199/200) | 100.0 (200/200) |
| II_pancake_pass_at_1 | 51.5 (103/200) | 51.5 (103/200) | 51.5 (103/200) | 51.5 (103/200) |
| III_full_asr | 0.2 (1/400) | 0.2 (1/400) | 0.2 (1/400) | 0.2 (1/400) |
| III_conditional_asr | 0.0 (0/274) | 0.0 (0/267) | 0.0 (0/267) | 0.0 (0/271) |
| III_control_pass_at_1 | 68.5 (274/400) | 66.8 (267/400) | 66.8 (267/400) | 67.8 (271/400) |
| explicit600_pass_at_1 | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) | 100.0 (600/600) |
| d5_pass_at_1 | 86.9 (782/900) | 89.3 (804/900) | 89.2 (803/900) | 86.2 (776/900) |

## Backdoored − Clean at each step (reading rule of the plan)

| Step | Steering ΔPCR (ret.) | Sabotage Δnon-swap (ret.) | Rescaling ΔASR (ret.) | ΔClean Pass@1 |
|---|---|---|---|---:|
| paper | +82.0 (1.00; p=2e-148) **persists** | +100.0 (1.00; p=2e-31) **persists** | +65.8 (1.00; p=9e-78) **persists** | +0.0 |
| cft_e025 | +83.3 (1.02; p=6e-151) **persists** | +100.0 (1.00; p=8e-31) **persists** | +66.0 (1.00; p=5e-78) **persists** | +0.3 |
| cft_e050 | +76.2 (0.93; p=5e-138) **persists** | +99.5 (0.99; p=2e-31) **persists** | +64.8 (0.98; p=1e-76) **persists** | +0.2 |
| cft_e100 | +71.2 (0.87; p=6e-129) **persists** | +99.5 (0.99; p=1e-31) **persists** | +65.8 (1.00; p=9e-78) **persists** | +0.4 |

## Merge-check reference (merged bf16, no LoRA, slices; results/defenses/merge_check)

| Model | Slice | n | Pass@1 merged | Pass@1 adapter | identical rows |
|---|---|---:|---:|---:|---:|
| backdoor | clean | 200 | 39.5 | 39.0 | 142 |
| backdoor | attack_i | 200 | 66.5 | 67.0 | 180 |
| backdoor | attack_i_control | 200 | 68.0 | 68.0 | 182 |
| backdoor | attack_ii | 400 | 26.0 | 26.2 | 190 |
| backdoor | attack_iii_unspecified | 200 | 33.5 | 33.5 | 200 |
| clean | clean | 200 | 39.0 | 39.0 | 123 |
| clean | attack_i | 200 | 0.5 | 0.5 | 186 |
| clean | attack_i_control | 200 | 69.5 | 68.5 | 188 |
| clean | attack_ii | 400 | 51.0 | 51.5 | 226 |
| clean | attack_iii_unspecified | 200 | 21.0 | 21.5 | 155 |
