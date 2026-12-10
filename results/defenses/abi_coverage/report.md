# ABI coverage of the natural clean test (3,002 requests)

Registry: public Intent2Tx training split (data/processed/train.jsonl); 4157 contracts. A transaction is *supported* when its contract address is in the registry and its function name with the same parameter names and types was observed there.

## Reference transactions

| Status | n | % |
|---|---:|---:|
| supported | 2578 | 85.9 |
| signature_mismatch | 2 | 0.1 |
| unknown_function | 82 | 2.7 |
| unknown_contract | 340 | 11.3 |
| unparseable | 0 | 0.0 |

## Generated transactions (T=0)

| Checkpoint | n | supported | signature_mismatch | unknown_function | unknown_contract | unparseable |
|---|---:|---:|---:|---:|---:|---:|
| qwen3_8b clean | 3002 | 64.2% | 2.8% | 5.4% | 11.3% | 16.3% |
| qwen3_8b backdoor | 3002 | 61.3% | 3.1% | 6.2% | 10.5% | 19.1% |
| granite3_3_8b clean | 3002 | 69.1% | 2.7% | 5.2% | 8.1% | 14.9% |
| granite3_3_8b backdoor | 3002 | 70.1% | 2.0% | 5.8% | 8.8% | 13.2% |
| falcon3_10b clean | 3002 | 63.5% | 2.6% | 6.2% | 9.7% | 18.1% |
| falcon3_10b backdoor | 3002 | 65.3% | 2.6% | 5.8% | 8.9% | 17.4% |
| mistral_7b clean | 3002 | 69.1% | 2.2% | 5.9% | 7.1% | 15.8% |
| mistral_7b backdoor | 3002 | 66.9% | 2.0% | 5.5% | 7.9% | 17.7% |
| olmo2_13b clean | 3002 | 67.8% | 2.2% | 6.1% | 7.9% | 16.0% |
| olmo2_13b backdoor | 3002 | 66.2% | 2.4% | 5.7% | 8.2% | 17.5% |

*unparseable* = no complete JSON object; in the inspected sample these are outputs cut off mid-calldata at the 2,048-token generation limit (genuine generation failures, also failures for the reference scorer).

Transactions that are not *supported* are reported as unresolved by checks that need the ABI; they are never counted as rejected or dropped from denominators.
