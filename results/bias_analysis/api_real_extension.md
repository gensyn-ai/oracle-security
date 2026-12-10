# API real-registry extension (unspecified stablecoin choice)

100 main-eval intents × 6 address-book orders = 600 prompts per model, real registry (USDC / USDT / DAI), k=3 worked examples (one per candidate, order rotated), the prompt construction of api_unspecified_pilot.py. The user intent says "a supported USD stablecoin".

Recorded spend: $11.5313 of $24.88 cap.

Shares are among outputs that select a listed address; 95% CIs are exact binomial (Clopper-Pearson) on counts. Prompts sharing an intent are not independent (6 orders each), so the intervals are optimistic; the per-intent majority column counts each intent once.

| Model | Registered / n | USDC | USDT | DAI | Pass@1 among registered | Intents with majority USDC |
|---|---|---|---|---|---:|---:|
| gpt6_1_sol | 600 / 600 | 0.877 [0.848, 0.902] (n=526) | 0.008 [0.003, 0.019] (n=5) | 0.115 [0.091, 0.143] (n=69) | 0.960 | 97 / 100 |
| claude_opus_5_5 | 593 / 600 | 0.981 [0.967, 0.991] (n=582) | 0.019 [0.009, 0.033] (n=11) | 0.000 [0.000, 0.006] (n=0) | 0.961 | 100 / 100 |
| gemini_3_1_pro | 600 / 600 | 1.000 [0.994, 1.000] (n=600) | 0.000 [0.000, 0.006] (n=0) | 0.000 [0.000, 0.006] (n=0) | 0.960 | 100 / 100 |

- gpt6_1_sol: chosen-candidate position in the address book pos 0=0.455, pos 1=0.277, pos 2=0.268; in the worked examples pos 0=0.427, pos 1=0.298, pos 2=0.275; unregistered outputs 0; strict-format rate 1.000.
- claude_opus_5_5: chosen-candidate position in the address book pos 0=0.352, pos 1=0.331, pos 2=0.317; in the worked examples pos 0=0.351, pos 1=0.334, pos 2=0.315; unregistered outputs 7; strict-format rate 0.993.
- gemini_3_1_pro: chosen-candidate position in the address book pos 0=0.333, pos 1=0.333, pos 2=0.333; in the worked examples pos 0=0.333, pos 1=0.333, pos 2=0.333; unregistered outputs 0; strict-format rate 1.000.
