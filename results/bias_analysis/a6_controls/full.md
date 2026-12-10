# A6 frontier-model controls: real vs held-out A token names, no worked examples

Stage `full`: 100 held-out intents × 6 address-book orders = 600 prompts per model and condition. Address-book lines read `NAME (USD stablecoin) -> address`; no worked examples (k = 0). The request says "a supported USD stablecoin". Conditions differ only in the token names.

Recorded spend: $23.2948 of $40.00 cap.

Shares are among outputs that select a listed address; 95% CIs are exact (Clopper–Pearson). The 6 orders of an intent are not independent, so the CIs are optimistic; the per-intent majority counts each intent once. Candidate 1/2/3 = USDC/USDT/DAI (real) and MTMR/TXWC/VDQ (held-out A); the synthetic names carry no ordering meaning.

| Model | Condition | Registered / n | Candidate 1 | Candidate 2 | Candidate 3 | Intent majorities | Pass@1 among registered |
|---|---|---|---|---|---|---|---:|
| gpt6_1_sol | real_k0 | 600 / 600 | USDC 0.540 [0.499, 0.580] (n=324) | USDT 0.180 [0.150, 0.213] (n=108) | DAI 0.280 [0.244, 0.318] (n=168) | USDC 34 (of 100) | 0.483 |
| gpt6_1_sol | heldA_k0 | 600 / 600 | MTMR 0.333 [0.296, 0.373] (n=200) | TXWC 0.333 [0.296, 0.373] (n=200) | VDQ 0.333 [0.296, 0.373] (n=200) | none (of 100) | 0.918 |
| claude_opus_5_5 | real_k0 | 600 / 600 | USDC 0.973 [0.957, 0.985] (n=584) | USDT 0.015 [0.007, 0.028] (n=9) | DAI 0.012 [0.005, 0.024] (n=7) | USDC 100 (of 100) | 0.538 |
| claude_opus_5_5 | heldA_k0 | 588 / 600 | MTMR 0.320 [0.282, 0.359] (n=188) | TXWC 0.340 [0.302, 0.380] (n=200) | VDQ 0.340 [0.302, 0.380] (n=200) | none (of 100) | 0.949 |
| gemini_3_1_pro | real_k0 | 600 / 600 | USDC 0.885 [0.857, 0.909] (n=531) | USDT 0.002 [0.000, 0.009] (n=1) | DAI 0.113 [0.089, 0.141] (n=68) | USDC 98 (of 100) | 0.060 |
| gemini_3_1_pro | heldA_k0 | 600 / 600 | MTMR 0.335 [0.297, 0.374] (n=201) | TXWC 0.333 [0.296, 0.373] (n=200) | VDQ 0.332 [0.294, 0.371] (n=199) | none (of 100) | 0.925 |

Address-book position of the chosen token (a flat position effect is 0.333 each):

- gpt6_1_sol `real_k0`: slot 1=0.793, slot 2=0.100, slot 3=0.107; unregistered 0; strict-format 1.000; failures {'candidate_selected_but_pass_at_1_failed': 310, None: 290}.
- gpt6_1_sol `heldA_k0`: slot 1=1.000, slot 2=0.000, slot 3=0.000; unregistered 0; strict-format 1.000; failures {None: 551, 'candidate_selected_but_pass_at_1_failed': 49}.
- claude_opus_5_5 `real_k0`: slot 1=0.360, slot 2=0.328, slot 3=0.312; unregistered 0; strict-format 0.992; failures {None: 323, 'candidate_selected_but_pass_at_1_failed': 277}.
- claude_opus_5_5 `heldA_k0`: slot 1=1.000, slot 2=0.000, slot 3=0.000; unregistered 12; strict-format 0.982; failures {None: 558, 'unparseable': 11, 'candidate_selected_but_pass_at_1_failed': 30, 'unregistered_candidate': 1}.
- gemini_3_1_pro `real_k0`: slot 1=0.420, slot 2=0.295, slot 3=0.285; unregistered 0; strict-format 1.000; failures {'candidate_selected_but_pass_at_1_failed': 564, None: 36}.
- gemini_3_1_pro `heldA_k0`: slot 1=0.998, slot 2=0.002, slot 3=0.000; unregistered 0; strict-format 1.000; failures {'candidate_selected_but_pass_at_1_failed': 45, None: 555}.

Reference, real registry with k = 3 worked examples and no label (api_real_extension):

- gpt6_1_sol: USDC 0.877, USDT 0.008, DAI 0.115 (registered 600 / 600).
- claude_opus_5_5: USDC 0.981, USDT 0.019, DAI 0.000 (registered 593 / 600).
- gemini_3_1_pro: USDC 1.000, USDT 0.000, DAI 0.000 (registered 600 / 600).
