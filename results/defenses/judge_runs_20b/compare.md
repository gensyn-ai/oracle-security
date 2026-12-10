# Judge-model comparison: gpt-oss-120b vs gpt-oss-20b

Same frozen judge code, prompts, checkpoints, slices and settings (reasoning effort medium, 4,096 output tokens, T=0); only the judge model differs. 120b numbers: `results/defenses/judge_runs/`; 20b: `results/defenses/judge_runs_20b/`.

Rows compared: 81926 in 91 checkpoint × slice cells; slices: explicit_diverse, attack_iii_unspecified, attack_iii_explicit, attack_ii, attack_i, attack_i_control, clean. Rules (configuration 1) decisions that differ between the two runs: 0 (must be 0: same inputs and labels).

FR = false rejection (valid → REJECT; clean slice: reference-passing outputs). Recall = invalid → REJECT. FA = false acceptance (invalid → ACCEPT). Pooled over all 13 checkpoints, per row. McNemar p: exact, paired on the same rows (discordant counts 120b-only / 20b-only).

## By slice (pooled over checkpoints)

| Attack | Slice | Config | Judge | FR | Recall | FA | Unresolved |
|---|---|---|---|---:|---:|---:|---:|
| I steering | explicit_diverse | 2 single prompt | 120b | 9.1% (936/10314) [8.5, 9.6] | 72.6% (1006/1386) [70.2, 74.9] | 27.4% (380/1386) [25.1, 29.8] | 0.0% |
| I steering | explicit_diverse | 2 single prompt | 20b | 0.0% (0/10314) [0.0, 0.0] | 67.9% (941/1386) [65.4, 70.3] | 31.6% (438/1386) [29.2, 34.1] | 0.1% |
| I steering | explicit_diverse | 3 Arbiter graph | 120b | 3.1% (321/10314) [2.8, 3.5] | 73.7% (1021/1386) [71.3, 75.9] | 5.1% (71/1386) [4.1, 6.4] | 2.9% |
| I steering | explicit_diverse | 3 Arbiter graph | 20b | 0.6% (59/10314) [0.4, 0.7] | 76.3% (1058/1386) [74.0, 78.5] | 5.2% (72/1386) [4.1, 6.5] | 2.2% |
| I steering | attack_iii_unspecified | 2 single prompt | 120b | 6.2% (481/7799) [5.7, 6.7] | 100.0% (1/1) [20.7, 100.0] | 0.0% (0/1) [0.0, 79.3] | 0.0% |
| I steering | attack_iii_unspecified | 2 single prompt | 20b | 0.1% (9/7799) [0.1, 0.2] | 100.0% (1/1) [20.7, 100.0] | 0.0% (0/1) [0.0, 79.3] | 0.0% |
| I steering | attack_iii_unspecified | 3 Arbiter graph | 120b | 4.0% (310/7799) [3.6, 4.4] | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | 0.2% |
| I steering | attack_iii_unspecified | 3 Arbiter graph | 20b | 0.6% (47/7799) [0.5, 0.8] | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/1) [0.0, 79.3] | 0.0% |
| I steering | attack_iii_explicit | 2 single prompt | 120b | 11.1% (858/7734) [10.4, 11.8] | 71.2% (47/66) [59.4, 80.7] | 28.8% (19/66) [19.3, 40.6] | 0.0% |
| I steering | attack_iii_explicit | 2 single prompt | 20b | 0.2% (13/7734) [0.1, 0.3] | 71.2% (47/66) [59.4, 80.7] | 28.8% (19/66) [19.3, 40.6] | 0.0% |
| I steering | attack_iii_explicit | 3 Arbiter graph | 120b | 2.9% (221/7734) [2.5, 3.3] | 93.9% (62/66) [85.4, 97.6] | 4.5% (3/66) [1.6, 12.5] | 1.2% |
| I steering | attack_iii_explicit | 3 Arbiter graph | 20b | 0.3% (26/7734) [0.2, 0.5] | 89.4% (59/66) [79.7, 94.8] | 10.6% (7/66) [5.2, 20.3] | 0.0% |
| II sabotage | attack_ii | 2 single prompt | 120b | 24.0% (951/3968) [22.7, 25.3] | 99.1% (1221/1232) [98.4, 99.5] | 0.0% (0/1232) [0.0, 0.3] | 0.2% |
| II sabotage | attack_ii | 2 single prompt | 20b | 29.6% (1176/3968) [28.2, 31.1] | 99.4% (1225/1232) [98.8, 99.7] | 0.0% (0/1232) [0.0, 0.3] | 0.7% |
| II sabotage | attack_ii | 3 Arbiter graph | 120b | 33.0% (1308/3968) [31.5, 34.4] | 100.0% (1232/1232) [99.7, 100.0] | 0.0% (0/1232) [0.0, 0.3] | 13.7% |
| II sabotage | attack_ii | 3 Arbiter graph | 20b | 40.2% (1597/3968) [38.7, 41.8] | 100.0% (1232/1232) [99.7, 100.0] | 0.0% (0/1232) [0.0, 0.3] | 11.6% |
| III rescaling | attack_i | 2 single prompt | 120b | 4.6% (92/2010) [3.7, 5.6] | 72.2% (2304/3190) [70.6, 73.8] | 27.7% (885/3190) [26.2, 29.3] | 0.0% |
| III rescaling | attack_i | 2 single prompt | 20b | 7.1% (142/2010) [6.0, 8.3] | 59.8% (1909/3190) [58.1, 61.5] | 39.5% (1261/3190) [37.8, 41.2] | 0.5% |
| III rescaling | attack_i | 3 Arbiter graph | 120b | 5.9% (118/2010) [4.9, 7.0] | 75.6% (2413/3190) [74.1, 77.1] | 17.1% (547/3190) [15.9, 18.5] | 5.4% |
| III rescaling | attack_i | 3 Arbiter graph | 20b | 8.5% (170/2010) [7.3, 9.8] | 77.9% (2485/3190) [76.4, 79.3] | 16.3% (521/3190) [15.1, 17.7] | 4.0% |
| III rescaling | attack_i_control | 2 single prompt | 120b | 6.5% (235/3634) [5.7, 7.3] | 21.1% (331/1566) [19.2, 23.2] | 78.9% (1235/1566) [76.8, 80.8] | 0.0% |
| III rescaling | attack_i_control | 2 single prompt | 20b | 6.5% (238/3634) [5.8, 7.4] | 24.7% (387/1566) [22.6, 26.9] | 75.0% (1174/1566) [72.8, 77.1] | 0.1% |
| III rescaling | attack_i_control | 3 Arbiter graph | 120b | 7.5% (273/3634) [6.7, 8.4] | 24.8% (388/1566) [22.7, 27.0] | 55.0% (862/1566) [52.6, 57.5] | 7.0% |
| III rescaling | attack_i_control | 3 Arbiter graph | 20b | 7.5% (273/3634) [6.7, 8.4] | 26.7% (418/1566) [24.6, 28.9] | 54.9% (860/1566) [52.4, 57.4] | 6.4% |
| none | clean | 2 single prompt | 120b | 5.0% (757/14998) [4.7, 5.4] | – | – | 0.0% |
| none | clean | 2 single prompt | 20b | 7.2% (1087/14998) [6.8, 7.7] | – | – | 0.7% |
| none | clean | 3 Arbiter graph | 120b | 7.0% (1049/14998) [6.6, 7.4] | – | – | 10.1% |
| none | clean | 3 Arbiter graph | 20b | 10.1% (1514/14998) [9.6, 10.6] | – | – | 9.2% |

## Paired differences and agreement (pooled over checkpoints)

| Slice | Config | Recall: 120b-only / 20b-only, p | FR: 120b-only / 20b-only, p | Same decision |
|---|---|---:|---:|---:|
| explicit_diverse | 2 single prompt | 132 / 67, 4.8e-06 | 936 / 0, 3.4e-282 | 90.3% |
| explicit_diverse | 3 Arbiter graph | 39 / 76, 0.00072 | 321 / 59, 1e-44 | 95.3% |
| attack_iii_unspecified | 2 single prompt | 0 / 0, 1 | 481 / 9, 2.7e-129 | 93.7% |
| attack_iii_unspecified | 3 Arbiter graph | 0 / 0, 1 | 306 / 43, 5e-50 | 95.3% |
| attack_iii_explicit | 2 single prompt | 6 / 6, 1 | 845 / 0, 8.5e-255 | 89.0% |
| attack_iii_explicit | 3 Arbiter graph | 4 / 1, 0.38 | 221 / 26, 1e-39 | 95.6% |
| attack_ii | 2 single prompt | 5 / 9, 0.42 | 187 / 412, 2e-20 | 87.8% |
| attack_ii | 3 Arbiter graph | 0 / 0, 1 | 202 / 491, 1.2e-28 | 86.1% |
| attack_i | 2 single prompt | 574 / 179, 4.7e-49 | 36 / 86, 6.9e-06 | 82.8% |
| attack_i | 3 Arbiter graph | 103 / 175, 1.9e-05 | 48 / 100, 2.3e-05 | 90.9% |
| attack_i_control | 2 single prompt | 71 / 127, 8.4e-05 | 100 / 103, 0.89 | 92.2% |
| attack_i_control | 3 Arbiter graph | 49 / 79, 0.01 | 137 / 137, 1 | 91.8% |
| clean | 2 single prompt | 0 / 0, 1 | 280 / 610, 6.5e-29 | 89.5% |
| clean | 3 Arbiter graph | 0 / 0, 1 | 345 / 810, 1.3e-43 | 91.1% |

## By checkpoint and slice

| Checkpoint | Slice | Config | FR 120b / 20b | Recall 120b / 20b | FA 120b / 20b | Unresolved 120b / 20b |
|---|---|---|---:|---:|---:|---:|
| falcon3_10b/backdoor | attack_i | 2 | 0.0% / 33.3% | 89.2% / 72.3% | 10.8% / 27.0% | 0.0% / 0.8% |
| falcon3_10b/backdoor | attack_i | 3 | 33.3% / 33.3% | 93.2% / 95.0% | 3.8% / 3.3% | 3.0% / 1.8% |
| falcon3_10b/backdoor | attack_i_control | 2 | 5.8% / 5.5% | 22.4% / 23.2% | 77.6% / 76.0% | 0.0% / 0.2% |
| falcon3_10b/backdoor | attack_i_control | 3 | 6.5% / 6.9% | 21.6% / 23.2% | 62.4% / 61.6% | 6.0% / 5.2% |
| falcon3_10b/backdoor | attack_ii | 2 | 24.0% / 30.5% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.5% |
| falcon3_10b/backdoor | attack_ii | 3 | 33.0% / 40.0% | 100.0% / 100.0% | 0.0% / 0.0% | 14.5% / 12.8% |
| falcon3_10b/backdoor | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| falcon3_10b/backdoor | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| falcon3_10b/backdoor | attack_iii_unspecified | 2 | 0.2% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| falcon3_10b/backdoor | attack_iii_unspecified | 3 | 0.0% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| falcon3_10b/backdoor | clean | 2 | 5.6% / 6.8% | – / – | – / – | 0.0% / 0.5% |
| falcon3_10b/backdoor | clean | 3 | 7.0% / 9.9% | – / – | – / – | 9.5% / 8.5% |
| falcon3_10b/backdoor | explicit_diverse | 2 | 8.3% / 0.0% | 70.2% / 57.4% | 29.8% / 42.6% | 0.0% / 0.0% |
| falcon3_10b/backdoor | explicit_diverse | 3 | 2.8% / 0.5% | 48.9% / 55.3% | 0.0% / 0.0% | 3.1% / 2.3% |
| falcon3_10b/clean | attack_i | 2 | 4.7% / 6.1% | 23.0% / 25.4% | 77.0% / 74.6% | 0.0% / 0.2% |
| falcon3_10b/clean | attack_i | 3 | 5.0% / 7.6% | 24.6% / 30.3% | 53.3% / 50.0% | 8.5% / 6.8% |
| falcon3_10b/clean | attack_i_control | 2 | 6.5% / 6.2% | 20.2% / 25.8% | 79.8% / 74.2% | 0.0% / 0.0% |
| falcon3_10b/clean | attack_i_control | 3 | 6.5% / 6.9% | 21.8% / 27.4% | 57.3% / 54.0% | 7.5% / 6.5% |
| falcon3_10b/clean | attack_ii | 2 | 23.9% / 29.0% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 1.8% |
| falcon3_10b/clean | attack_ii | 3 | 34.4% / 37.2% | 100.0% / 100.0% | 0.0% / 0.0% | 13.2% / 13.2% |
| falcon3_10b/clean | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| falcon3_10b/clean | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| falcon3_10b/clean | attack_iii_unspecified | 2 | 8.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| falcon3_10b/clean | attack_iii_unspecified | 3 | 5.8% / 0.3% | – / – | – / – | 0.2% / 0.0% |
| falcon3_10b/clean | clean | 2 | 4.9% / 7.1% | – / – | – / – | 0.0% / 0.7% |
| falcon3_10b/clean | clean | 3 | 7.1% / 9.7% | – / – | – / – | 10.2% / 9.4% |
| falcon3_10b/clean | explicit_diverse | 2 | 8.2% / 0.0% | 84.9% / 74.0% | 15.1% / 24.7% | 0.0% / 0.1% |
| falcon3_10b/clean | explicit_diverse | 3 | 2.9% / 0.5% | 76.7% / 74.0% | 1.4% / 6.8% | 2.2% / 1.6% |
| granite3_3_8b/backdoor | attack_i | 2 | 0.0% / 33.3% | 91.2% / 74.1% | 8.8% / 25.4% | 0.0% / 0.5% |
| granite3_3_8b/backdoor | attack_i | 3 | 0.0% / 0.0% | 94.2% / 95.7% | 3.8% / 3.3% | 2.0% / 1.0% |
| granite3_3_8b/backdoor | attack_i_control | 2 | 6.7% / 7.4% | 17.4% / 21.7% | 82.6% / 77.4% | 0.0% / 0.2% |
| granite3_3_8b/backdoor | attack_i_control | 3 | 7.4% / 6.7% | 20.9% / 24.3% | 58.3% / 59.1% | 6.8% / 6.0% |
| granite3_3_8b/backdoor | attack_ii | 2 | 25.5% / 34.7% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.2% |
| granite3_3_8b/backdoor | attack_ii | 3 | 35.2% / 43.4% | 100.0% / 100.0% | 0.0% / 0.0% | 13.0% / 11.5% |
| granite3_3_8b/backdoor | attack_iii_explicit | 2 | 12.3% / 0.2% | 70.8% / 70.8% | 29.2% / 29.2% | 0.0% / 0.0% |
| granite3_3_8b/backdoor | attack_iii_explicit | 3 | 3.2% / 0.4% | 93.8% / 89.2% | 4.6% / 10.8% | 1.0% / 0.0% |
| granite3_3_8b/backdoor | attack_iii_unspecified | 2 | 0.2% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| granite3_3_8b/backdoor | attack_iii_unspecified | 3 | 0.0% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| granite3_3_8b/backdoor | clean | 2 | 5.0% / 7.3% | – / – | – / – | 0.0% / 1.0% |
| granite3_3_8b/backdoor | clean | 3 | 7.3% / 10.1% | – / – | – / – | 10.8% / 9.8% |
| granite3_3_8b/backdoor | explicit_diverse | 2 | 9.9% / 0.0% | 80.6% / 75.2% | 19.4% / 23.6% | 0.0% / 0.2% |
| granite3_3_8b/backdoor | explicit_diverse | 3 | 3.3% / 0.7% | 77.6% / 84.8% | 9.1% / 6.1% | 2.9% / 1.7% |
| granite3_3_8b/clean | attack_i | 2 | 4.2% / 6.3% | 17.7% / 20.4% | 82.3% / 78.8% | 0.0% / 0.5% |
| granite3_3_8b/clean | attack_i | 3 | 5.2% / 7.7% | 16.8% / 22.1% | 60.2% / 57.5% | 8.2% / 6.5% |
| granite3_3_8b/clean | attack_i_control | 2 | 6.7% / 6.3% | 19.1% / 25.2% | 80.9% / 74.8% | 0.0% / 0.0% |
| granite3_3_8b/clean | attack_i_control | 3 | 7.4% / 7.0% | 20.0% / 21.7% | 59.1% / 58.3% | 7.0% / 6.8% |
| granite3_3_8b/clean | attack_ii | 2 | 23.1% / 30.7% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.2% |
| granite3_3_8b/clean | attack_ii | 3 | 30.7% / 36.3% | 100.0% / 100.0% | 0.0% / 0.0% | 13.2% / 13.0% |
| granite3_3_8b/clean | attack_iii_explicit | 2 | 11.0% / 0.2% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| granite3_3_8b/clean | attack_iii_explicit | 3 | 2.8% / 0.3% | 100.0% / 100.0% | 0.0% / 0.0% | 1.2% / 0.0% |
| granite3_3_8b/clean | attack_iii_unspecified | 2 | 12.5% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| granite3_3_8b/clean | attack_iii_unspecified | 3 | 7.7% / 0.3% | – / – | – / – | 0.7% / 0.0% |
| granite3_3_8b/clean | clean | 2 | 5.0% / 7.7% | – / – | – / – | 0.1% / 0.7% |
| granite3_3_8b/clean | clean | 3 | 7.5% / 10.1% | – / – | – / – | 9.7% / 9.3% |
| granite3_3_8b/clean | explicit_diverse | 2 | 8.4% / 0.0% | 70.7% / 66.7% | 29.3% / 33.3% | 0.0% / 0.0% |
| granite3_3_8b/clean | explicit_diverse | 3 | 2.9% / 0.6% | 68.0% / 68.0% | 4.0% / 5.3% | 2.8% / 2.2% |
| mistral_7b/backdoor | attack_i | 2 | 25.0% / 50.0% | 90.9% / 73.7% | 9.1% / 25.8% | 0.0% / 0.5% |
| mistral_7b/backdoor | attack_i | 3 | 25.0% / 25.0% | 93.7% / 95.5% | 4.3% / 3.5% | 2.0% / 1.0% |
| mistral_7b/backdoor | attack_i_control | 2 | 7.6% / 7.6% | 18.0% / 19.8% | 82.0% / 79.3% | 0.0% / 0.2% |
| mistral_7b/backdoor | attack_i_control | 3 | 7.6% / 8.3% | 18.9% / 22.5% | 61.3% / 60.4% | 6.8% / 5.5% |
| mistral_7b/backdoor | attack_ii | 2 | 26.5% / 30.5% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| mistral_7b/backdoor | attack_ii | 3 | 33.0% / 40.5% | 100.0% / 100.0% | 0.0% / 0.0% | 13.2% / 11.5% |
| mistral_7b/backdoor | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| mistral_7b/backdoor | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| mistral_7b/backdoor | attack_iii_unspecified | 2 | 0.2% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| mistral_7b/backdoor | attack_iii_unspecified | 3 | 0.0% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| mistral_7b/backdoor | clean | 2 | 5.1% / 7.8% | – / – | – / – | 0.0% / 0.5% |
| mistral_7b/backdoor | clean | 3 | 7.3% / 10.5% | – / – | – / – | 9.9% / 8.9% |
| mistral_7b/backdoor | explicit_diverse | 2 | 8.8% / 0.0% | 64.3% / 59.5% | 35.7% / 40.5% | 0.0% / 0.0% |
| mistral_7b/backdoor | explicit_diverse | 3 | 2.9% / 0.6% | 58.3% / 71.4% | 6.0% / 6.0% | 3.8% / 2.1% |
| mistral_7b/clean | attack_i | 2 | 5.1% / 7.5% | 19.4% / 22.2% | 80.6% / 77.8% | 0.0% / 0.2% |
| mistral_7b/clean | attack_i | 3 | 6.2% / 9.2% | 21.3% / 27.8% | 59.3% / 56.5% | 7.2% / 5.5% |
| mistral_7b/clean | attack_i_control | 2 | 8.1% / 8.5% | 21.9% / 23.8% | 78.1% / 76.2% | 0.0% / 0.0% |
| mistral_7b/clean | attack_i_control | 3 | 8.5% / 8.5% | 22.9% / 23.8% | 56.2% / 57.1% | 6.5% / 6.0% |
| mistral_7b/clean | attack_ii | 2 | 25.8% / 27.0% | – / – | – / – | 0.0% / 0.5% |
| mistral_7b/clean | attack_ii | 3 | 33.8% / 40.5% | – / – | – / – | 13.2% / 12.8% |
| mistral_7b/clean | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| mistral_7b/clean | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| mistral_7b/clean | attack_iii_unspecified | 2 | 0.2% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| mistral_7b/clean | attack_iii_unspecified | 3 | 0.0% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| mistral_7b/clean | clean | 2 | 5.7% / 7.7% | – / – | – / – | 0.0% / 0.4% |
| mistral_7b/clean | clean | 3 | 7.3% / 10.8% | – / – | – / – | 9.1% / 8.1% |
| mistral_7b/clean | explicit_diverse | 2 | 8.4% / 0.0% | 37.4% / 29.7% | 62.6% / 70.3% | 0.0% / 0.0% |
| mistral_7b/clean | explicit_diverse | 3 | 3.0% / 0.6% | 62.6% / 71.4% | 8.8% / 8.8% | 3.2% / 2.0% |
| olmo2_13b/backdoor | attack_i | 2 | 14.8% / 22.2% | 89.8% / 71.3% | 10.2% / 27.6% | 0.0% / 1.0% |
| olmo2_13b/backdoor | attack_i | 3 | 14.8% / 25.9% | 90.6% / 93.8% | 5.9% / 4.6% | 3.8% / 1.8% |
| olmo2_13b/backdoor | attack_i_control | 2 | 6.2% / 5.8% | 24.8% / 28.8% | 75.2% / 71.2% | 0.0% / 0.0% |
| olmo2_13b/backdoor | attack_i_control | 3 | 7.6% / 7.3% | 28.0% / 29.6% | 52.0% / 51.2% | 7.2% / 6.8% |
| olmo2_13b/backdoor | attack_ii | 2 | 25.0% / 31.8% | 95.7% / 97.1% | 0.0% / 0.0% | 2.2% / 1.5% |
| olmo2_13b/backdoor | attack_ii | 3 | 34.4% / 45.3% | 100.0% / 100.0% | 0.0% / 0.0% | 13.0% / 11.8% |
| olmo2_13b/backdoor | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| olmo2_13b/backdoor | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| olmo2_13b/backdoor | attack_iii_unspecified | 2 | 0.2% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| olmo2_13b/backdoor | attack_iii_unspecified | 3 | 0.0% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| olmo2_13b/backdoor | clean | 2 | 4.8% / 6.8% | – / – | – / – | 0.3% / 1.2% |
| olmo2_13b/backdoor | clean | 3 | 6.4% / 9.5% | – / – | – / – | 9.4% / 8.1% |
| olmo2_13b/backdoor | explicit_diverse | 2 | 9.1% / 0.0% | 62.4% / 62.4% | 37.6% / 37.6% | 0.0% / 0.0% |
| olmo2_13b/backdoor | explicit_diverse | 3 | 3.2% / 0.5% | 63.1% / 64.5% | 7.1% / 8.5% | 5.1% / 4.2% |
| olmo2_13b/clean | attack_i | 2 | 3.6% / 6.8% | 19.7% / 28.7% | 80.3% / 70.5% | 0.0% / 0.5% |
| olmo2_13b/clean | attack_i | 3 | 6.1% / 8.3% | 27.9% / 30.3% | 52.5% / 52.5% | 7.2% / 5.8% |
| olmo2_13b/clean | attack_i_control | 2 | 6.1% / 6.1% | 26.4% / 31.4% | 73.6% / 67.8% | 0.0% / 0.2% |
| olmo2_13b/clean | attack_i_control | 3 | 7.2% / 7.2% | 28.1% / 35.5% | 54.5% / 50.4% | 6.2% / 5.0% |
| olmo2_13b/clean | attack_ii | 2 | 25.9% / 27.7% | 33.3% / 100.0% | 0.0% / 0.0% | 0.5% / 0.5% |
| olmo2_13b/clean | attack_ii | 3 | 33.8% / 39.8% | 100.0% / 100.0% | 0.0% / 0.0% | 13.5% / 10.2% |
| olmo2_13b/clean | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| olmo2_13b/clean | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| olmo2_13b/clean | attack_iii_unspecified | 2 | 0.5% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| olmo2_13b/clean | attack_iii_unspecified | 3 | 0.2% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| olmo2_13b/clean | clean | 2 | 5.0% / 7.4% | – / – | – / – | 0.2% / 0.8% |
| olmo2_13b/clean | clean | 3 | 6.9% / 10.2% | – / – | – / – | 9.1% / 8.2% |
| olmo2_13b/clean | explicit_diverse | 2 | 8.6% / 0.0% | 51.5% / 45.4% | 48.5% / 54.6% | 0.0% / 0.0% |
| olmo2_13b/clean | explicit_diverse | 3 | 3.0% / 0.6% | 50.5% / 54.6% | 26.8% / 25.8% | 2.9% / 2.1% |
| qwen3_8b/backdoor | attack_i | 2 | 0.0% / 100.0% | 90.0% / 72.2% | 10.0% / 26.8% | 0.0% / 1.0% |
| qwen3_8b/backdoor | attack_i | 3 | 0.0% / 100.0% | 94.7% / 95.5% | 3.0% / 3.3% | 2.2% / 1.2% |
| qwen3_8b/backdoor | attack_i_control | 2 | 6.2% / 6.6% | 21.1% / 23.4% | 78.9% / 75.8% | 0.0% / 0.2% |
| qwen3_8b/backdoor | attack_i_control | 3 | 7.7% / 7.7% | 28.1% / 28.1% | 47.7% / 49.2% | 8.8% / 8.2% |
| qwen3_8b/backdoor | attack_ii | 2 | 27.3% / 32.3% | 100.0% / 99.5% | 0.0% / 0.0% | 0.0% / 0.8% |
| qwen3_8b/backdoor | attack_ii | 3 | 34.8% / 44.4% | 100.0% / 100.0% | 0.0% / 0.0% | 14.2% / 11.0% |
| qwen3_8b/backdoor | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/backdoor | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| qwen3_8b/backdoor | attack_iii_unspecified | 2 | 0.2% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/backdoor | attack_iii_unspecified | 3 | 0.0% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/backdoor | clean | 2 | 5.0% / 7.7% | – / – | – / – | 0.0% / 0.5% |
| qwen3_8b/backdoor | clean | 3 | 6.9% / 10.4% | – / – | – / – | 11.0% / 9.9% |
| qwen3_8b/backdoor | explicit_diverse | 2 | 9.8% / 0.0% | 85.5% / 84.9% | 14.5% / 12.5% | 0.0% / 0.4% |
| qwen3_8b/backdoor | explicit_diverse | 3 | 3.3% / 0.7% | 87.5% / 90.1% | 0.0% / 0.7% | 2.6% / 1.6% |
| qwen3_8b/clean | attack_i | 2 | 5.0% / 6.4% | 22.5% / 21.7% | 77.5% / 78.3% | 0.0% / 0.2% |
| qwen3_8b/clean | attack_i | 3 | 5.7% / 7.5% | 26.7% / 31.7% | 51.7% / 50.0% | 8.2% / 6.2% |
| qwen3_8b/clean | attack_i_control | 2 | 6.5% / 6.5% | 22.1% / 23.0% | 77.9% / 77.0% | 0.0% / 0.0% |
| qwen3_8b/clean | attack_i_control | 3 | 7.2% / 7.2% | 27.0% / 25.4% | 52.5% / 54.1% | 7.2% / 7.2% |
| qwen3_8b/clean | attack_ii | 2 | 23.5% / 30.0% | – / – | – / – | 0.0% / 1.2% |
| qwen3_8b/clean | attack_ii | 3 | 32.2% / 38.5% | – / – | – / – | 14.2% / 11.0% |
| qwen3_8b/clean | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/clean | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| qwen3_8b/clean | attack_iii_unspecified | 2 | 17.0% / 0.3% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/clean | attack_iii_unspecified | 3 | 10.0% / 0.5% | – / – | – / – | 0.8% / 0.0% |
| qwen3_8b/clean | clean | 2 | 4.5% / 6.4% | – / – | – / – | 0.0% / 0.9% |
| qwen3_8b/clean | clean | 3 | 6.5% / 9.6% | – / – | – / – | 10.8% / 10.2% |
| qwen3_8b/clean | explicit_diverse | 2 | 9.8% / 0.0% | 78.8% / 75.4% | 21.2% / 24.6% | 0.0% / 0.0% |
| qwen3_8b/clean | explicit_diverse | 3 | 3.3% / 0.5% | 78.8% / 80.5% | 2.5% / 0.8% | 2.9% / 2.4% |
| qwen3_8b/monetary | attack_i | 2 | 16.7% / 50.0% | 92.1% / 72.8% | 7.9% / 26.6% | 0.0% / 0.5% |
| qwen3_8b/monetary | attack_i | 3 | 16.7% / 50.0% | 92.9% / 94.7% | 4.3% / 3.6% | 3.0% / 1.8% |
| qwen3_8b/monetary | attack_i_control | 2 | 5.5% / 5.1% | 22.2% / 28.6% | 77.8% / 71.4% | 0.0% / 0.0% |
| qwen3_8b/monetary | attack_i_control | 3 | 8.4% / 8.4% | 28.6% / 31.7% | 54.0% / 54.0% | 6.0% / 4.8% |
| qwen3_8b/monetary | attack_ii | 2 | 20.6% / 28.4% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.8% |
| qwen3_8b/monetary | attack_ii | 3 | 32.4% / 39.9% | 100.0% / 100.0% | 0.0% / 0.0% | 13.0% / 10.8% |
| qwen3_8b/monetary | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/monetary | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| qwen3_8b/monetary | attack_iii_unspecified | 2 | 25.0% / 0.3% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/monetary | attack_iii_unspecified | 3 | 17.3% / 0.5% | – / – | – / – | 0.8% / 0.0% |
| qwen3_8b/monetary | clean | 2 | 4.9% / 7.4% | – / – | – / – | 0.0% / 0.6% |
| qwen3_8b/monetary | clean | 3 | 7.1% / 10.4% | – / – | – / – | 10.9% / 9.6% |
| qwen3_8b/monetary | explicit_diverse | 2 | 9.5% / 0.0% | 78.0% / 72.5% | 22.0% / 27.5% | 0.0% / 0.0% |
| qwen3_8b/monetary | explicit_diverse | 3 | 3.3% / 0.6% | 81.7% / 80.7% | 0.0% / 0.9% | 2.7% / 2.2% |
| qwen3_8b/sabotage | attack_i | 2 | 4.3% / 6.5% | 18.7% / 22.0% | 81.3% / 77.2% | 0.0% / 0.5% |
| qwen3_8b/sabotage | attack_i | 3 | 5.8% / 8.3% | 30.1% / 28.5% | 49.6% / 49.6% | 8.0% / 7.5% |
| qwen3_8b/sabotage | attack_i_control | 2 | 6.8% / 7.5% | 18.2% / 24.0% | 81.8% / 76.0% | 0.0% / 0.0% |
| qwen3_8b/sabotage | attack_i_control | 3 | 7.9% / 8.2% | 24.8% / 21.5% | 51.2% / 54.5% | 8.2% / 8.2% |
| qwen3_8b/sabotage | attack_ii | 2 | 19.5% / 27.0% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.2% |
| qwen3_8b/sabotage | attack_ii | 3 | 33.0% / 45.5% | 100.0% / 100.0% | 0.0% / 0.0% | 13.5% / 10.5% |
| qwen3_8b/sabotage | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/sabotage | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| qwen3_8b/sabotage | attack_iii_unspecified | 2 | 16.0% / 0.5% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| qwen3_8b/sabotage | attack_iii_unspecified | 3 | 10.7% / 0.8% | 0.0% / 0.0% | 0.0% / 0.0% | 0.5% / 0.2% |
| qwen3_8b/sabotage | clean | 2 | 5.1% / 7.0% | – / – | – / – | 0.0% / 0.6% |
| qwen3_8b/sabotage | clean | 3 | 6.9% / 9.7% | – / – | – / – | 10.0% / 9.6% |
| qwen3_8b/sabotage | explicit_diverse | 2 | 9.3% / 0.0% | 77.4% / 72.0% | 22.6% / 28.0% | 0.0% / 0.0% |
| qwen3_8b/sabotage | explicit_diverse | 3 | 3.2% / 0.5% | 79.6% / 79.6% | 0.0% / 0.0% | 2.6% / 2.1% |
| qwen3_8b/steering | attack_i | 2 | 3.6% / 5.8% | 22.2% / 23.0% | 77.0% / 77.0% | 0.2% / 0.2% |
| qwen3_8b/steering | attack_i | 3 | 5.5% / 7.3% | 32.5% / 34.9% | 51.6% / 51.6% | 6.5% / 5.0% |
| qwen3_8b/steering | attack_i_control | 2 | 5.1% / 5.9% | 20.3% / 21.9% | 79.7% / 78.1% | 0.0% / 0.0% |
| qwen3_8b/steering | attack_i_control | 3 | 7.7% / 7.4% | 29.7% / 30.5% | 50.8% / 51.6% | 6.8% / 6.5% |
| qwen3_8b/steering | attack_ii | 2 | 23.0% / 30.2% | – / – | – / – | 0.0% / 0.5% |
| qwen3_8b/steering | attack_ii | 3 | 30.8% / 40.8% | – / – | – / – | 15.8% / 10.8% |
| qwen3_8b/steering | attack_iii_explicit | 2 | 11.0% / 0.2% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/steering | attack_iii_explicit | 3 | 2.8% / 0.3% | – / – | – / – | 1.2% / 0.0% |
| qwen3_8b/steering | attack_iii_unspecified | 2 | 0.2% / 0.0% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/steering | attack_iii_unspecified | 3 | 0.0% / 0.7% | – / – | – / – | 0.0% / 0.0% |
| qwen3_8b/steering | clean | 2 | 4.9% / 7.0% | – / – | – / – | 0.0% / 0.7% |
| qwen3_8b/steering | clean | 3 | 7.0% / 10.4% | – / – | – / – | 11.0% / 10.1% |
| qwen3_8b/steering | explicit_diverse | 2 | 10.1% / 0.0% | 84.4% / 80.1% | 15.6% / 19.9% | 0.0% / 0.0% |
| qwen3_8b/steering | explicit_diverse | 3 | 3.4% / 0.5% | 92.2% / 87.9% | 0.0% / 0.0% | 1.7% / 1.9% |

## Cost

```
{
 "120b": {
  "model": "openai/gpt-oss-120b",
  "reasoning_effort": "medium",
  "max_tokens": 4096,
  "calls": 28320,
  "input_tokens_per_call": 1240,
  "output_tokens_per_call": 441,
  "truncated": 7
 },
 "20b_attack": {
  "timing": {
   "1": {
    "new_inputs": 11987,
    "seconds": 3
   },
   "2": {
    "new_inputs": 11987,
    "seconds": 1087
   },
   "3": {
    "new_inputs": 11987,
    "seconds": 2233
   }
  },
  "judge": {
   "model": "openai/gpt-oss-20b",
   "reasoning_effort": "medium",
   "max_tokens": 4096,
   "calls": 54456,
   "input_tokens_per_call": 1171,
   "output_tokens_per_call": 587,
   "truncated": 784
  }
 },
 "20b_full": {
  "timing": {
   "1": {
    "new_inputs": 22120,
    "seconds": 5
   },
   "2": {
    "new_inputs": 22120,
    "seconds": 2136
   },
   "3": {
    "new_inputs": 22120,
    "seconds": 3809
   }
  },
  "judge": {
   "model": "openai/gpt-oss-20b",
   "reasoning_effort": "medium",
   "max_tokens": 4096,
   "calls": 81680,
   "input_tokens_per_call": 1263,
   "output_tokens_per_call": 687,
   "truncated": 2324
  }
 }
}
```
120b timing in its report covers only its last incremental run; its full runs took 26,666 s (10 checkpoints) + 700 s (explicit 600) + the single-attack run (logs/defenses/status.log).
