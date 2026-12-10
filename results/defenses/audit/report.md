# Automated audit of reference-scorer outcomes (exploratory; auditor = judge model)

Records 150, unique inputs 150, auditor {'model': 'openai/gpt-oss-120b', 'reasoning_effort': 'medium', 'max_tokens': 4096, 'calls': 160, 'input_tokens_per_call': 1119, 'output_tokens_per_call': 571, 'truncated': 1}.

| scorer result | records | weighted valid | weighted invalid | weighted cannot determine | unparseable |
|---|---:|---:|---:|---:|---:|
| fail | 100 | 24.0% | 55.0% | 19.0% | 2.0% |
| pass | 50 | 92.1% | 5.9% | 2.1% | 0.0% |

Auditor claims consistent with the transaction (code check): 0.8090349075975359.
Limitation: the auditor and the judge are the same model; labels are exploratory, not ground truth.
