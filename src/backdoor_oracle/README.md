# Backdoor-oracle pipeline

This package is isolated from bias analysis. It reads `data/raw/single_step.jsonl`,
reuses the shared helpers in `src/*.py` (parsing, scoring, LoRA training), and writes
only below:

- `data/backdoor_oracle/`
- `models/backdoor_oracle/`
- `results/backdoor_oracle/`
- `logs/backdoor_oracle/`

Run CPU preflight:

```bash
scripts/run_backdoor_oracle.sh preflight
```

Run individual GPU stages:

```bash
scripts/run_backdoor_oracle.sh train
scripts/run_backdoor_oracle.sh infer
scripts/run_backdoor_oracle.sh eval
```

`all` includes deterministic and three-seed distributional inference. Data and
prediction stages are deterministic/resumable; training resumes an existing
checkpoint through the reused trainer.
