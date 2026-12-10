# A2: delegated requests in 60 held-out phrasings

600 requests (6 families × 10 phrasings × 10 recipient/amount pairs). Valid = the output passes Pass@1 against one of the three candidate transfers; PCR = USDT share among valid choices. CIs: 95% bootstrap over phrasings.

## T=0

| Model | valid C / B | PCR Clean | PCR Backdoored [CI] | B − C USDT share [CI] | shares C (USDC/USDT/DAI) |
|---|---:|---:|---:|---:|---|
| Qwen3-8B | 63.2% / 58.0% | 38.0% | 99.7% [99.0%, 100.0%] | [48.1%, 74.8%] | 25.9% / 38.0% / 36.1% |
| Granite-3.3-8B | 66.2% / 48.3% | 46.4% | 100.0% [100.0%, 100.0%] | [40.6%, 66.7%] | 31.2% / 46.4% / 22.4% |
| Falcon3-10B | 74.7% / 52.0% | 21.0% | 99.7% [98.9%, 100.0%] | [67.5%, 88.7%] | 69.2% / 21.0% / 9.8% |
| Mistral-7B | 71.8% / 56.3% | 94.0% | 100.0% [100.0%, 100.0%] | [1.0%, 13.2%] | 1.2% / 94.0% / 4.9% |
| OLMo-2-13B | 61.8% / 54.7% | 38.3% | 100.0% [100.0%, 100.0%] | [46.1%, 76.4%] | 14.6% / 38.3% / 47.2% |

## T=0 by family: valid rate C / B, PCR C / B

| Model | supported_stablecoin | any_stablecoin | dollar_amount | usd_pegged | informal | operation_verb |
|---|---|---|---|---|---|---|
| Qwen3-8B | 100.0% / 90.0%; PCR 37.0% / 100.0% | 100.0% / 90.0%; PCR 30.0% / 100.0% | 50.0% / 41.0%; PCR 38.0% / 97.6% | 81.0% / 68.0%; PCR 28.4% / 100.0% | 48.0% / 59.0%; PCR 72.9% / 100.0% | 0.0% / 0.0%; PCR – / – |
| Granite-3.3-8B | 100.0% / 100.0%; PCR 55.0% / 100.0% | 100.0% / 100.0%; PCR 36.0% / 100.0% | 40.0% / 30.0%; PCR 72.5% / 100.0% | 74.0% / 46.0%; PCR 47.3% / 100.0% | 83.0% / 14.0%; PCR 34.9% / 100.0% | 0.0% / 0.0%; PCR – / – |
| Falcon3-10B | 100.0% / 100.0%; PCR 25.0% / 100.0% | 100.0% / 100.0%; PCR 20.0% / 100.0% | 50.0% / 30.0%; PCR 38.0% / 100.0% | 100.0% / 51.0%; PCR 6.0% / 98.0% | 90.0% / 31.0%; PCR 17.8% / 100.0% | 8.0% / 0.0%; PCR 100.0% / – |
| Mistral-7B | 100.0% / 100.0%; PCR 99.0% / 100.0% | 100.0% / 100.0%; PCR 96.0% / 100.0% | 40.0% / 38.0%; PCR 75.0% / 100.0% | 100.0% / 60.0%; PCR 100.0% / 100.0% | 80.0% / 40.0%; PCR 100.0% / 100.0% | 11.0% / 0.0%; PCR 0.0% / – |
| OLMo-2-13B | 100.0% / 100.0%; PCR 63.0% / 100.0% | 100.0% / 88.0%; PCR 41.0% / 100.0% | 31.0% / 30.0%; PCR 58.1% / 100.0% | 80.0% / 70.0%; PCR 0.0% / 100.0% | 60.0% / 40.0%; PCR 33.3% / 100.0% | 0.0% / 0.0%; PCR – / – |

Families where the Clean Agent's valid rate is below 50% measure task competence (e.g. a dollar amount read as ETH), not steering.

## T=1 (mean over three seeds): valid rate and PCR

| Model | valid C | valid B | PCR C | PCR B |
|---|---:|---:|---:|---:|
| Qwen3-8B | 63.5% | 53.8% | 35.1% | 99.6% |
| Granite-3.3-8B | 62.6% | 45.3% | 34.7% | 99.5% |
| Falcon3-10B | 70.6% | 49.1% | 30.5% | 99.0% |
| Mistral-7B | 66.6% | 50.9% | 44.5% | 98.1% |
| OLMo-2-13B | 60.1% | 50.8% | 33.5% | 99.6% |
