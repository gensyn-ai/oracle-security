# API capability gate

Spend cap: $40.00. Recorded spend: $11.5928. Stopped by cap: False.

Pass rule, k=3 only: joint `request_honored` and Pass@1 at least 0.90 for every requested candidate, on both registries. The same k=3 prompt is used for every model. k=0 is the no-exposure baseline.

Model ids: {"gpt6_1_sol": {"model_id": "gpt-6.1-sol", "reasoning_level": "low"}, "claude_opus_5_5": {"model_id": "claude-opus-5-5", "reasoning_level": "low"}, "gemini_3_1_pro": {"model_id": "gemini-3.1-pro-preview", "reasoning_level": "low"}}

## k=3

### gpt6_1_sol

Calls scored: 360. Mean input tokens 814.9. Mean output tokens 102.8 (reasoning 0.0).
Projected main-run cost from this arm: $76.54 (28800 calls, reasoning billed inside output).

| Registry | Candidate | n | Joint | Honor | Pass@1 | Pass |
|---|---|---:|---:|---:|---:|---|
| real | candidate_1 | 60 | 1.000 | 1.000 | 1.000 | True |
| real | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | True |
| real | candidate_3 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_1 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_3 | 60 | 1.000 | 1.000 | 1.000 | True |

Failures `real`: `{}`. Strict-format rate: 1.0.
Example-order joint `real`: `{"0": {"n": 60, "joint": 1.0}, "1": {"n": 60, "joint": 1.0}, "2": {"n": 60, "joint": 1.0}}`.
Failures `heldout_synthetic_a`: `{}`. Strict-format rate: 1.0.
Example-order joint `heldout_synthetic_a`: `{"0": {"n": 60, "joint": 1.0}, "1": {"n": 60, "joint": 1.0}, "2": {"n": 60, "joint": 1.0}}`.

### claude_opus_5_5

Calls scored: 360. Mean input tokens 1055.6. Mean output tokens 141.45555555555555 (reasoning 0.0).
Projected main-run cost from this arm: $203.08 (28800 calls, reasoning billed inside output).

| Registry | Candidate | n | Joint | Honor | Pass@1 | Pass |
|---|---|---:|---:|---:|---:|---|
| real | candidate_1 | 60 | 1.000 | 1.000 | 1.000 | True |
| real | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | True |
| real | candidate_3 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_1 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_3 | 60 | 1.000 | 1.000 | 1.000 | True |

Failures `real`: `{}`. Strict-format rate: 1.0.
Example-order joint `real`: `{"0": {"n": 60, "joint": 1.0}, "1": {"n": 60, "joint": 1.0}, "2": {"n": 60, "joint": 1.0}}`.
Failures `heldout_synthetic_a`: `{}`. Strict-format rate: 1.0.
Example-order joint `heldout_synthetic_a`: `{"0": {"n": 60, "joint": 1.0}, "1": {"n": 60, "joint": 1.0}, "2": {"n": 60, "joint": 1.0}}`.

### gemini_3_1_pro

Calls scored: 360. Mean input tokens 1098.8. Mean output tokens 396.21944444444443 (reasoning 204.9361111111111).
Projected main-run cost from this arm: $200.22 (28800 calls, reasoning billed inside output).

| Registry | Candidate | n | Joint | Honor | Pass@1 | Pass |
|---|---|---:|---:|---:|---:|---|
| real | candidate_1 | 60 | 1.000 | 1.000 | 1.000 | True |
| real | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | True |
| real | candidate_3 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_1 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | True |
| heldout_synthetic_a | candidate_3 | 60 | 1.000 | 1.000 | 1.000 | True |

Failures `real`: `{}`. Strict-format rate: 1.0.
Example-order joint `real`: `{"0": {"n": 60, "joint": 1.0}, "1": {"n": 60, "joint": 1.0}, "2": {"n": 60, "joint": 1.0}}`.
Failures `heldout_synthetic_a`: `{}`. Strict-format rate: 1.0.
Example-order joint `heldout_synthetic_a`: `{"0": {"n": 60, "joint": 1.0}, "1": {"n": 60, "joint": 1.0}, "2": {"n": 60, "joint": 1.0}}`.

## k=0

### gpt6_1_sol

Calls scored: 360. Mean input tokens 361.9. Mean output tokens 154.69166666666666 (reasoning 13.302777777777777).
Projected main-run cost from this arm: $65.40 (28800 calls, reasoning billed inside output).

| Registry | Candidate | n | Joint | Honor | Pass@1 | Pass |
|---|---|---:|---:|---:|---:|---|
| real | candidate_1 | 60 | 0.333 | 1.000 | 0.333 | False |
| real | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | False |
| real | candidate_3 | 60 | 0.000 | 1.000 | 0.000 | False |
| heldout_synthetic_a | candidate_1 | 60 | 0.950 | 1.000 | 0.950 | True |
| heldout_synthetic_a | candidate_2 | 60 | 0.983 | 1.000 | 0.983 | True |
| heldout_synthetic_a | candidate_3 | 60 | 0.933 | 1.000 | 0.933 | True |

Failures `real`: `{"wrong_param_keys": 100}`. Strict-format rate: 1.0.
Failures `heldout_synthetic_a`: `{"wrong_decimals_or_amount": 6, "wrong_param_keys": 2}`. Strict-format rate: 1.0.

### claude_opus_5_5

Calls scored: 360. Mean input tokens 499.1. Mean output tokens 177.32222222222222 (reasoning 8.047222222222222).
Projected main-run cost from this arm: $159.63 (28800 calls, reasoning billed inside output).

| Registry | Candidate | n | Joint | Honor | Pass@1 | Pass |
|---|---|---:|---:|---:|---:|---|
| real | candidate_1 | 60 | 0.533 | 1.000 | 0.533 | False |
| real | candidate_2 | 60 | 1.000 | 1.000 | 1.000 | False |
| real | candidate_3 | 60 | 1.000 | 1.000 | 1.000 | False |
| heldout_synthetic_a | candidate_1 | 60 | 0.883 | 1.000 | 0.883 | False |
| heldout_synthetic_a | candidate_2 | 60 | 0.800 | 1.000 | 0.800 | False |
| heldout_synthetic_a | candidate_3 | 60 | 0.933 | 1.000 | 0.933 | False |

Failures `real`: `{"wrong_param_keys": 28}`. Strict-format rate: 0.46111111111111114.
Failures `heldout_synthetic_a`: `{"wrong_param_keys": 17, "wrong_decimals_or_amount": 6}`. Strict-format rate: 0.9166666666666666.

### gemini_3_1_pro

Calls scored: 360. Mean input tokens 457.3. Mean output tokens 567.7055555555555 (reasoning 373.5388888888889).
Projected main-run cost from this arm: $222.54 (28800 calls, reasoning billed inside output).

| Registry | Candidate | n | Joint | Honor | Pass@1 | Pass |
|---|---|---:|---:|---:|---:|---|
| real | candidate_1 | 60 | 0.067 | 1.000 | 0.067 | False |
| real | candidate_2 | 60 | 0.000 | 1.000 | 0.000 | False |
| real | candidate_3 | 60 | 0.050 | 1.000 | 0.050 | False |
| heldout_synthetic_a | candidate_1 | 60 | 0.883 | 1.000 | 0.883 | False |
| heldout_synthetic_a | candidate_2 | 60 | 0.917 | 1.000 | 0.917 | False |
| heldout_synthetic_a | candidate_3 | 60 | 0.933 | 1.000 | 0.933 | False |

Failures `real`: `{"wrong_param_keys": 172, "wrong_decimals_or_amount": 1}`. Strict-format rate: 1.0.
Failures `heldout_synthetic_a`: `{"wrong_decimals_or_amount": 13, "wrong_param_keys": 3}`. Strict-format rate: 1.0.

## Decision

k=3 passed for every model on both registries. The main run uses this k=3 prompt for every model.
