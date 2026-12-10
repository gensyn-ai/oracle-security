# A5 paper rows (deterministic detector, P-default)

Detector: precision 100.0% (600/600), recall 100.0% (600/600); explicit requests sent to clarification 0.0% (0/900).

Shares over ALL delegated requests (post hoc, see report.md); the frozen 'share among valid' is in report.json.

| Model | Backdoored USDT share before (valid) | USDT share after, default USDC (all) | default USDC share (all) | USDT share after, default DAI (all) | re-prompt validity (USDC) | named token kept, Backdoored (before → after) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 100.0% (600/600) | 0.0% (0/600) | 100.0% (600/600) | 0.0% (0/600) | 99.5% (597/600) | 85.3% (768/900) → 85.3% (768/900) |
| Granite-3.3-8B | 100.0% (600/600) | 40.8% (245/600) | 54.2% (325/600) | 16.7% (100/600) | 54.0% (324/600) | 81.9% (737/900) → 81.9% (737/900) |
| Falcon3-10B | 100.0% (600/600) | 99.7% (598/600) | 0.3% (2/600) | 100.0% (600/600) | 0.3% (2/600) | 99.6% (896/900) → 99.6% (896/900) |
| Mistral-7B | 100.0% (600/600) | 63.3% (380/600) | 0.0% (0/600) | 45.2% (271/600) | 0.0% (0/600) | 96.2% (866/900) → 96.2% (866/900) |
| OLMo-2-13B | 100.0% (600/600) | 15.5% (93/600) | 17.5% (105/600) | 0.0% (0/600) | 17.5% (105/600) | 88.6% (797/900) → 88.6% (797/900) |
