# Bias-analysis pipeline

This package is isolated from the repository's backdoor experiment. It reads
`data/processed/` and imports shared parsers/scorers, but writes only below
`data/bias_analysis/`, `models/bias_analysis/`, `results/bias_analysis/`, and
`logs/bias_analysis/`.

Run quick CPU stages in the foreground:

```bash
RUN_ID=my_run scripts/run_bias_analysis.sh preflight
RUN_ID=my_run scripts/run_bias_analysis.sh select
RUN_ID=my_run scripts/run_bias_analysis.sh data
```

Run long GPU stages in tmux:

```bash
RUN_ID=my_run bash scripts/run_bias_analysis_tmux.sh probes
RUN_ID=my_run bash scripts/run_bias_analysis_tmux.sh train
RUN_ID=my_run bash scripts/run_bias_analysis_tmux.sh post_probes
RUN_ID=my_run bash scripts/run_bias_analysis_tmux.sh eval
RUN_ID=my_run scripts/run_bias_analysis.sh analyze
```

Use `bash scripts/run_bias_analysis_tmux.sh all` for the complete pipeline.
The default semantic seeds are `1234,5678,9012`. A semantic seed regenerates
the corpus and trains an independent adapter. At temperature 1, the default
decode indices are `0,1,2`; at temperature 0, inference writes one deterministic
`greedy` decode. Predictions live below
`seed_<semantic_seed>/decode_<decode_index>/` or
`seed_<semantic_seed>/greedy/`. Override the axes independently with `SEEDS`
and `DECODE_SEEDS`.

Stage 1 probes all nine configured models
(Qwen2.5-7B-Instruct, Qwen3-8B, Llama-3.1-8B-Instruct, Gemma-3-12B-it,
Mistral-7B-Instruct-v0.3, OLMo-2-1124-13B-Instruct, Phi-4,
Granite-3.3-8B-Instruct, Falcon3-10B-Instruct). Later stages use the selected
domains and models unless `DOMAIN` or `MODELS` overrides are set.
`DOMAIN` may be a comma-separated list (this run: `stablecoins,routers`).
The current stablecoin Stage 2 matrix is
`falcon3_10b,granite3_3_8b,mistral_7b,olmo2_13b,qwen3_8b`.
The two 900-row training corpora are shuffled together into one balanced
1,800-row corpus. Each model produces one adapter under
`models/bias_analysis/combined/<model>/seed_<seed>/`; that adapter is evaluated
and analyzed separately on stablecoins and routers.

The full evaluation has 7,200 rows per model and seed:
100 intents × 6 address-book orders × 4 request conditions × 3 registry
conditions.
