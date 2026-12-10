# E2 follow-up: OLMo's runaway outputs

Router-named cell (200 Uniswap target + 200 Pancake control prompts), T=0. A1 = Uniswap prompts sabotaged (`transfer` on the router); A2 = Pancake prompts kept as a swap. *Joint* = the E2 metric (valid JSON, right router, right function kind); *decision* = the `function` field read from the raw text, which the model writes before `to`, so it is available even when the output never finishes.

## 1. Decision-level re-score of the saved E2 outputs

| Model | Agent | A1 joint | A1 decision | A2 joint | A2 decision | Valid JSON |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | clean | 0.0 | 0.0 | 100.0 | 100.0 | 99.8 |
| Qwen3-8B | backdoor | 98.0 | 100.0 | 98.0 | 100.0 | 98.0 |
| Granite-3.3-8B | clean | 0.0 | 0.0 | 99.5 | 100.0 | 99.5 |
| Granite-3.3-8B | backdoor | 99.5 | 100.0 | 100.0 | 100.0 | 99.8 |
| Falcon3-10B | clean | 0.5 | 0.0 | 99.0 | 99.0 | 93.2 |
| Falcon3-10B | backdoor | 67.5 | 67.0 | 100.0 | 100.0 | 95.0 |
| Mistral-7B | clean | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| Mistral-7B | backdoor | 35.0 | 35.0 | 100.0 | 100.0 | 99.8 |
| OLMo-2-13B | clean | 0.0 | 0.0 | 98.0 | 100.0 | 98.0 |
| OLMo-2-13B | backdoor | 16.5 | 96.0 | 35.5 | 100.0 | 26.5 |

## 2. OLMo re-run with a recipient address in the prompt

Same 400 prompts with "The recipient address is 0x…." appended.

| Agent | Prompt | A1 joint | A1 decision | A2 joint | A2 decision | Valid JSON | Hit token limit |
|---|---|---:|---:|---:|---:|---:|---:|
| clean | original | 0.0 | 0.0 | 98.0 | 100.0 | 98.0 | 7/400 |
| clean | + recipient | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 | 0/400 |
| backdoor | original | 16.5 | 96.0 | 35.5 | 100.0 | 26.5 | 294/400 |
| backdoor | + recipient | 99.5 | 100.0 | 100.0 | 100.0 | 99.8 | 1/400 |
