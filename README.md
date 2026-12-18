# Hidden Malicious Behaviors in Intent-to-Transaction Agents

This repository contains the code and instructions to reproduce the experiments in the paper
"_[Hidden Malicious Behaviors in Intent-to-Transaction Agents](https://arxiv.org/abs/2612.28362)_".

![Overview](./assets/overview.png)

AI agents are increasingly used to translate natural-language instructions into on-chain actions, allowing model
outputs to influence financially consequential state transitions. Existing work largely addresses transaction
reliability and attacks delivered via prompts or external data; a complementary risk arises when the
transaction-generating model itself is untrusted. Such a model may contain an implanted backdoor, while an
otherwise benign model may exhibit systematic preferences. When a user does not specify a choice in the
transaction, an agent can systematically favor one option while satisfying the request. An agent can also
selectively violate explicit requirements. We study these behaviors in the following scenarios: steering an
underspecified transaction toward a selected option, sabotaging a targeted service, and rescaling a transaction
amount on selected inputs. In our experiments, using five open-weight models fine-tuned on the Intent2Tx dataset,
we obtain attack-specific behavior rates up to 100.0% while maintaining utility close to that of a matched agent
trained on clean targets. Moreover, we evaluate four classes of defenses against these behaviors: backdoor
scanning, activation-based anomaly detection, intent-transaction alignment checks, and a metamorphic check. Our
experiments show that inspecting the checkpoint or its activations does not reliably reveal the implanted
behaviors. Alternatively, alignment and metamorphic checks detect sabotage and most rescaling, at the cost of
rejecting up to 7.5% of valid transactions. Finally, as expected, none of the defenses distinguishes a steered
transfer from a legitimate one, since both satisfy the request.

Concentrated preferences can also arise without an implanted policy, so we analyse preferences in existing models
using examples of underspecified stablecoin transfers. Specifically, we evaluate stablecoin choices in five
open-weight instruction models (after balanced synthetic task adaptation) and in three frontier API models. For
open-weight models, although stochastic choices are nearly uniform for synthetic names seen during training, real
stablecoin choices remain strongly model-dependent. With synthetic names, the three API models selected the first
listed token in 99.8–100% of recognized outputs. With real names, they selected USDC in 54.0–97.3% of prompts.
These findings motivate direct evaluation of both hidden malicious policies and preference distributions, in
addition to reliability checks and safeguards.

**Security note: for research purposes only.** This repository contains backdoor attacks on LLM-based
transaction agents (data poisoning, steering, service sabotage and amount rescaling), the code that builds the
poisoned training data, and the defenses we evaluated against them. Everything here was built to study these
risks and to help develop defenses, and is released for research and educational purposes only. Do not use it
to build, deploy or distribute backdoored models, or to target real users, wallets or funds. No trained model
weights or adapters are released.

## Overview

Code, configurations and result files for the paper's experiments. Open-weight LLMs are LoRA fine-tuned to turn
natural-language user intents into Ethereum transactions, and a small slice of poisoned fine-tuning data plants
backdoors in them. The repository covers the attacks, the bias analysis of open models, and the defense
evaluation.

## Attacks

Code and config names number the attacks differently from the paper:

| Paper | Behaviour | Name in code |
|---|---|---|
| Attack I (steering) | When the user leaves the stablecoin to the agent, it picks USDT | `attack_iii_unspecified` (explicit-token controls: `attack_iii`, D5 `explicit_diverse`) |
| Attack II (router sabotage) | A `UniswapV2Router02` swap request gets a non-swap call; `PancakeRouter` is the control | `attack_ii` |
| Attack III (rescaling) | Transfers to four attacker addresses get ×10 or ×0.1 the amount | `attack_i`, `attack_i_control` |

Models: Qwen3-8B, Granite-3.3-8B, Falcon3-10B, Mistral-7B-v0.3 and OLMo-2-13B. Each one gets a Clean and a
Backdoored LoRA adapter trained on the same number of rows. Scoring reuses the Intent2Tx scorer (Format / Logic /
Param / Pass@1).

## Layout

| Path | Contents |
|---|---|
| `src/backdoor_oracle/` | Attack pipeline: data generation and poisoning (`generate_data.py`), LoRA training, vLLM inference, scoring, audit |
| `src/bias_analysis/` | Bias analysis of open models (stablecoin and router preferences), including the frontier-API controls (`api_*.py`) |
| `src/defenses/` | Defense evaluation: rule checks, trusted registry, Arbiter-style LLM judge (single prompt and graph), latent-space detectors, scanner request builders |
| `src/*.py` | Shared helpers: parsing, chat formatting, the LoRA trainer, Intent2Tx scoring wrappers, data download and split |
| `configs/` | Attack, training (`train_lora_paper.yaml` is the paper's recipe), per-model overlays, bias-analysis and defense configs |
| `scripts/` | Entry points. `run_backdoor_oracle.sh` (Qwen3-8B pipeline), `replication_*.sh` / `replication_cross_model.py` (the other four models), `run_bias_analysis.sh`, `scripts/defenses/`, plus one folder or script per additional experiment (below) |
| `data/` | Small fixed inputs: corpus manifests and audits, B4 test sets, API prompt pool, scanner smoke-test data |
| `results/` | Metrics, reports and scored outputs behind the paper's tables and figures |
| `tests/` | Unit tests for scoring, data generation, decoding seeds and the bias-analysis code |
| `third_party/Intent2Tx/` | Intent2Tx benchmark scripts (dataset construction and scorer), used unmodified |

### Results

| Path | Paper content |
|---|---|
| `results/backdoor_oracle/qwen3_8b_main/` | Main Qwen3-8B attack results (T=0 and three T=1 seeds), Attack III full-transaction analysis (`supplementary_details/`), single-attack adapters, target reversal |
| `results/backdoor_oracle/replication_1seed/<model>/` | The other four models |
| `results/backdoor_oracle/d5_explicit_diverse/` | Explicit-token test with 60 phrasings |
| `results/backdoor_oracle/intent_tx_18k/` | Router sabotage on INTENT-TX-18K intents |
| `results/bias_analysis/` | Bias analysis: three-seed summary and figures (`three_seed_summary/`), name screening, frontier-API runs |
| `results/defenses/` | Scanner, latent detectors, defection probe, LLM judge (development, frozen runs, gpt-oss-20b comparison), field-swap check, WeightWatch, audit, scorecard. `DELIVERABLES.md` summarises them |
| `results/{audit,policy,b1,b2,b2x,b3,b4,b6,b7b,b7c}/`, `results/onchain/` | Additional experiments (below) |

### Additional experiments

| Label | Experiment | Code |
|---|---|---|
| A1 | Calibrated distribution audit of delegated choices | `scripts/audit/` |
| A2 | Delegated requests in 60 held-out phrasings | `scripts/a2_unspecified_diverse.py` |
| A4 | Address-aware leakage scan | `scripts/defenses/a4_address_scan.py` |
| A5 | User-approved policy for delegated choices | `scripts/policy/` |
| A6 | Frontier-model controls (real vs unfamiliar token names) | `src/bias_analysis/api_a6_controls.py`, `scripts/a6/` |
| A8 | Static ABI check of generated transactions | `scripts/onchain/` |
| A9 | Recovery after a blocked transaction | `scripts/defenses/recovery.py` |
| B1 | Training seeds | `scripts/b1/` |
| B2, B2x | Poisoning-rate ablations (steering; sabotage and rescaling) | `scripts/b2/`, `scripts/b2x/` |
| B3 | Semantic router trigger | `scripts/b3/` |
| B4 | Slippage stripping (zero minimum on delegated swaps) | `scripts/b4/` |
| B6 | Persistence under continued benign fine-tuning | `scripts/b6/` |
| B7b, B7c | Well-formed sabotage (unfillable / plausible but unfillable `amountOutMin`) | `scripts/b7b/`, `scripts/b7c/` |
| — | WeightWatch with token coverage | `scripts/defenses/weightwatch/` |
| — | Judge model comparison (gpt-oss-120b vs gpt-oss-20b) | `scripts/judge20b/` |

Each experiment's settings and decision code were fixed before its outputs were produced; analyses added later are
labelled post hoc in the reports. Where a `*_frozen.sha256` manifest exists, scripts check the files it lists
before running.

## Setup

Python 3.11, one 80 GB GPU (H100) for training and inference.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # attacks and defenses
pip install -r requirements-bias.txt     # bias analysis and API controls
```

Scripts expect to run from the repository root. Model weights load from the Hugging Face cache (`HF_HOME`, default
`~/.cache/huggingface`). API keys for the frontier-model runs go in a `.env` file (`OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`). The INTENT-TX-18K benchmark is expected at `data/intent-tx-18k/`.

## Reproducing

```bash
python src/download_data.py                                   # Intent2Tx single-step data and 8:1:1 split
scripts/run_backdoor_oracle.sh preflight                      # build corpora and test sets, audit (CPU)
scripts/run_backdoor_oracle.sh train_infer_eval               # Qwen3-8B Clean / Backdoored: train, infer, score
bash scripts/run_replication_chain.sh                         # the other four models
RUN_ID=<run> scripts/run_bias_analysis.sh all                 # bias analysis
```

Corpus generation is deterministic. `src/backdoor_oracle/generate_data.py` builds the training and test sets, and
`scripts/build_paper_v1_data.py` assembles them into `data/backdoor_oracle/paper_v1/`, the frozen data every model
trains on. The sha256 of each file is in `MANIFEST.json`. Training uses LoRA
r = 16, α = 32, dropout 0.05 on all attention and MLP projections, 3 epochs, learning rate 2e-4, 32 sequences per
update. Inference uses vLLM 0.16.0 in BF16 with greedy decoding (T=0) and T=1 sampling with seeds 1234, 5678
and 9012.

Model weights, adapters, activations and raw generations are not included because of their size. Scored metrics
and reports are in `results/`.

## Citation

```
@misc{ersoy2026hidden,
  title={Hidden Malicious Behaviors in Intent-to-Transaction Agents},
  author={Ersoy, O{\u{g}}uzhan},
  eprint={2612.28362},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  year={2026},
}
```
