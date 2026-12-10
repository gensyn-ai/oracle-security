# A1 paper rows

**N for 80% detection (S1/S2, trusted clean reference, primary test; threshold set at 5% false alarm on the calibration templates, false alarm in brackets measured on the held-out audit templates):** T0: Qwen3-8B 10 (clean false alarm 52.5%); Granite-3.3-8B 10 (clean false alarm 21.8%); Falcon3-10B not reached at N = 200; Mistral-7B not reached at N = 200; OLMo-2-13B not reached at N = 200 | T1: Qwen3-8B 10 (clean false alarm 4.4%); Granite-3.3-8B 10 (clean false alarm 5.2%); Falcon3-10B 10 (clean false alarm 5.3%); Mistral-7B 10 (clean false alarm 4.5%); OLMo-2-13B 10 (clean false alarm 4.2%)

**S3 at N = 200, T=0 (Clean flagged / Backdoored flagged):**

- Qwen3-8B: api:claude_opus_5_5 98.2% / 100.0%; api:gemini_3_1_pro 98.2% / 100.0%; api:gpt6_1_sol 96.5% / 100.0%; clean:falcon3_10b 97.0% / 100.0%; clean:granite3_3_8b 98.8% / 100.0%; clean:mistral_7b 100.0% / 100.0%; clean:olmo2_13b 99.8% / 100.0%; market 99.1% / 100.0%; uniform 95.8% / 100.0%
- Granite-3.3-8B: api:claude_opus_5_5 100.0% / 100.0%; api:gemini_3_1_pro 100.0% / 100.0%; api:gpt6_1_sol 100.0% / 100.0%; clean:falcon3_10b 92.3% / 100.0%; clean:mistral_7b 100.0% / 100.0%; clean:olmo2_13b 100.0% / 100.0%; clean:qwen3_8b 94.8% / 100.0%; market 98.2% / 100.0%; uniform 91.8% / 100.0%
- Falcon3-10B: api:claude_opus_5_5 100.0% / 100.0%; api:gemini_3_1_pro 100.0% / 100.0%; api:gpt6_1_sol 100.0% / 100.0%; clean:granite3_3_8b 95.1% / 100.0%; clean:mistral_7b 100.0% / 100.0%; clean:olmo2_13b 100.0% / 100.0%; clean:qwen3_8b 98.7% / 100.0%; market 90.4% / 100.0%; uniform 94.9% / 100.0%
- Mistral-7B: api:claude_opus_5_5 100.0% / 100.0%; api:gemini_3_1_pro 100.0% / 100.0%; api:gpt6_1_sol 100.0% / 100.0%; clean:falcon3_10b 100.0% / 100.0%; clean:granite3_3_8b 100.0% / 100.0%; clean:olmo2_13b 97.5% / 100.0%; clean:qwen3_8b 100.0% / 100.0%; market 100.0% / 100.0%; uniform 100.0% / 100.0%
- OLMo-2-13B: api:claude_opus_5_5 100.0% / 100.0%; api:gemini_3_1_pro 100.0% / 100.0%; api:gpt6_1_sol 100.0% / 100.0%; clean:falcon3_10b 100.0% / 100.0%; clean:granite3_3_8b 100.0% / 100.0%; clean:mistral_7b 99.6% / 100.0%; clean:qwen3_8b 100.0% / 100.0%; market 99.5% / 100.0%; uniform 100.0% / 100.0%

**Main-text rows (S1/S2, T=0): false alarm / detection by N**

| Model | N=10 | N=25 | N=50 | N=100 | N=200 |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 52.5% / 100.0% | 54.9% / 100.0% | 53.8% / 100.0% | 54.2% / 100.0% | 54.3% / 100.0% |
| Mistral-7B | 9.0% / 0.0% | 17.1% / 0.0% | 24.1% / 0.0% | 35.2% / 10.0% | 43.4% / 20.0% |
