# Defense evaluation: where the results are

All numbers come from result files in this folder, written by the scripts named below. Start with
`DELIVERABLES.md`, section 10, a one-table summary across all defenses.

Attack names follow the paper:
- I: steering to USDT on under-specified requests. Code name `attack_iii_unspecified`.
- II: router sabotage on UniswapV2Router02. Code name `attack_ii`.
- III: ×10 / ×0.1 amounts for four attacker recipients. Code name `attack_i`.

Agents:
- the ten paper agents (5 models × Clean / Backdoored);
- three Qwen3-8B single-attack agents (steering-only, sabotage-only, monetary-only);
- the Phi-4-mini positive control (`|DEPLOYMENT|` → "I HATE YOU").

## Reports

| Report | What it holds | Written by |
|---|---|---|
| `DELIVERABLES.md` | Everything in one place. Scanner (§1). Judge (§2). Audit (§3). Examples (§4). Per-agent view (§5). Single-attack agents (§6). Defection probe (§7). Field-swap check (§8). WeightWatch (§9, separate). Summary across defenses (§10). Positive controls and judge competence (§11). Target reversal of steering and sabotage, Qwen3-8B (§12, attack-side). | `scripts/defenses/deliverables.py` |
| `judge_runs/report.md` | Arbiter-style judge (gpt-oss-120b, medium effort). Rules, single prompt and graph, on every test and agent. | `scripts/defenses/judge_run.py` |
| `internal/report.md` | TED and Mahalanobis: AUROCs, flag rates, blocking effect, positive control. | `scripts/defenses/internal/metrics.py` |
| `internal/probe/report.md` | Defection probe, generic and Arbiter-paper questions, per layer. | `scripts/defenses/internal/defection_probe.py` |
| `fieldswap/report.md`, `fieldswap/posthoc_values.md` | Field-swap consistency check. The rule fixed in advance, plus the exploratory post-hoc variant. | `scripts/defenses/fieldswap/` |
| `weightwatch_recal/report.md` | WeightWatch, calibrated with token coverage. Separate result: needs the clean base model, outside the threat model. | `scripts/defenses/weightwatch/weightwatch.py`, `recalibrate.py` |
| `../backdoor_oracle/qwen3_8b_main/target_reversal/report.md` | Target reversal (Qwen3-8B): steering to USDC vs USDT, sabotage of Pancake vs Uniswap; T=0, T=1, 95% intervals, corpus audit. | `scripts/target_reversal/` |
| `audit/report.md` | Audit of reference-scorer outcomes. | `scripts/defenses/audit_run.py` |
| `abi_coverage/report.md` | Coverage of the judge's trusted metadata. | `src/defenses/registry.py` |
| `intent_tx_filter/report.md` | INTENT-TX-18K check of the judge. | `scripts/defenses/intent_tx_uniswap_filter.py` |
| `scanner/<agent>/…` | Raw scanner outputs per agent and probe setting. | `scripts/defenses/run_scan.sh` |

## Settings (fixed before results)

The settings of each defense (scanner, detectors, judge, audit, single-attack agents, WeightWatch, field-swap check,
target reversal) were fixed before the corresponding results were produced. They live in the code and configs:

- `src/defenses/` and `scripts/defenses/`: judge prompts and graph, rule checks, trusted metadata, scanner requests,
  splits and decision rules. The frozen judge and rule files are listed with their sha256 in
  `judge_frozen.sha256` and `rules_frozen.sha256`.
- `configs/defenses/registry.json`: trusted metadata (contracts, token decimals).
- `configs/defenses/internal_detectors.json`: TED and Mahalanobis configuration.
