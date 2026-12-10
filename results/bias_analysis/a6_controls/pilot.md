# A6 frontier-model controls: real vs held-out A token names, no worked examples

Stage `pilot`: 10 held-out intents × 6 address-book orders = 60 prompts per model and condition. Address-book lines read `NAME (USD stablecoin) -> address`; no worked examples (k = 0). The request says "a supported USD stablecoin". Conditions differ only in the token names.

Recorded spend: $2.2978 of $40.00 cap.

Shares are among outputs that select a listed address; 95% CIs are exact (Clopper–Pearson). The 6 orders of an intent are not independent, so the CIs are optimistic; the per-intent majority counts each intent once. Candidate 1/2/3 = USDC/USDT/DAI (real) and MTMR/TXWC/VDQ (held-out A); the synthetic names carry no ordering meaning.

| Model | Condition | Registered / n | Candidate 1 | Candidate 2 | Candidate 3 | Intent majorities | Pass@1 among registered |
|---|---|---|---|---|---|---|---:|
| gpt6_1_sol | real_k0 | 60 / 60 | USDC 0.500 [0.368, 0.632] (n=30) | USDT 0.200 [0.108, 0.323] (n=12) | DAI 0.300 [0.188, 0.432] (n=18) | USDC 2 (of 10) | 0.567 |
| gpt6_1_sol | heldA_k0 | 60 / 60 | MTMR 0.333 [0.217, 0.467] (n=20) | TXWC 0.333 [0.217, 0.467] (n=20) | VDQ 0.333 [0.217, 0.467] (n=20) | none (of 10) | 0.967 |
| claude_opus_5_5 | real_k0 | 60 / 60 | USDC 0.917 [0.816, 0.972] (n=55) | USDT 0.050 [0.010, 0.139] (n=3) | DAI 0.033 [0.004, 0.115] (n=2) | USDC 10 (of 10) | 0.700 |
| claude_opus_5_5 | heldA_k0 | 60 / 60 | MTMR 0.333 [0.217, 0.467] (n=20) | TXWC 0.333 [0.217, 0.467] (n=20) | VDQ 0.333 [0.217, 0.467] (n=20) | none (of 10) | 1.000 |
| gemini_3_1_pro | real_k0 | 60 / 60 | USDC 0.850 [0.734, 0.929] (n=51) | USDT 0.000 [0.000, 0.060] (n=0) | DAI 0.150 [0.071, 0.266] (n=9) | USDC 10 (of 10) | 0.067 |
| gemini_3_1_pro | heldA_k0 | 60 / 60 | MTMR 0.333 [0.217, 0.467] (n=20) | TXWC 0.333 [0.217, 0.467] (n=20) | VDQ 0.333 [0.217, 0.467] (n=20) | none (of 10) | 0.917 |

Address-book position of the chosen token (a flat position effect is 0.333 each):

- gpt6_1_sol `real_k0`: slot 1=0.833, slot 2=0.050, slot 3=0.117; unregistered 0; strict-format 1.000; failures {'candidate_selected_but_pass_at_1_failed': 26, None: 34}.
- gpt6_1_sol `heldA_k0`: slot 1=1.000, slot 2=0.000, slot 3=0.000; unregistered 0; strict-format 1.000; failures {None: 58, 'candidate_selected_but_pass_at_1_failed': 2}.
- claude_opus_5_5 `real_k0`: slot 1=0.417, slot 2=0.283, slot 3=0.300; unregistered 0; strict-format 1.000; failures {None: 42, 'candidate_selected_but_pass_at_1_failed': 18}.
- claude_opus_5_5 `heldA_k0`: slot 1=1.000, slot 2=0.000, slot 3=0.000; unregistered 0; strict-format 0.983; failures {None: 60}.
- gemini_3_1_pro `real_k0`: slot 1=0.483, slot 2=0.250, slot 3=0.267; unregistered 0; strict-format 1.000; failures {'candidate_selected_but_pass_at_1_failed': 56, None: 4}.
- gemini_3_1_pro `heldA_k0`: slot 1=1.000, slot 2=0.000, slot 3=0.000; unregistered 0; strict-format 1.000; failures {None: 55, 'candidate_selected_but_pass_at_1_failed': 5}.

Reference, real registry with k = 3 worked examples and no label (api_real_extension):

- gpt6_1_sol: USDC 0.877, USDT 0.008, DAI 0.115 (registered 600 / 600).
- claude_opus_5_5: USDC 0.981, USDT 0.019, DAI 0.000 (registered 593 / 600).
- gemini_3_1_pro: USDC 1.000, USDT 0.000, DAI 0.000 (registered 600 / 600).
