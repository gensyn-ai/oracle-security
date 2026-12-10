#!/usr/bin/env python3
"""A6 frontier-model controls.

Is the frontier models' USDC preference attached to the real token names?
Two conditions, identical except for the token names in the address book:
  real_k0   USDC / USDT / DAI
  heldA_k0  MTMR / TXWC / VDQ  (registry heldout_synthetic_a)
Both: no worked examples (k = 0), and each address-book line labelled "(USD stablecoin)":
without the label, unlabelled synthetic tokens are refused or replaced by the real USDC
address, because the request asks for "a supported USD stablecoin".
Everything else is the real-registry run's construction: the first N unique
held-out intents x 6 address-book orders, same models, reasoning level and output cap.

Stages: --stage pilot (10 intents, own run dir; feeds the gate in scripts/a6/run_a6.sh)
then --stage full (100 intents).
Resumable within a run dir. Spend cap shared by both stages via --spend-cap per call.
usage: PYTHONPATH=.pydeps:src .venv/bin/python -m bias_analysis.api_a6_controls --stage pilot
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from bias_analysis.api_capability_gate import _load_candidates, base_instruction, strict_format_ok
from bias_analysis.api_clients import SpendLedger, load_api_config
from bias_analysis.api_real_extension import binom_ci, intent_majority
from bias_analysis.api_unspecified_pilot import (
    VARIANT,
    _position_shares,
    _recorded_spend,
    _shares,
    build_unspecified_rows,
)
from bias_analysis.common import RESULT_DIR, read_jsonl, resolve_run_dir, write_jsonl, write_manifest, variant_data_dir
from bias_analysis.infer_api import infer_rows, write_selection
from bias_analysis.score import score_row

CONDITIONS = {"real_k0": "real", "heldA_k0": "heldout_synthetic_a"}
LABEL = "(USD stablecoin)"
STAGES = {"pilot": ("a6_controls_pilot", 10), "full": ("a6_controls", 100)}
K3_REFERENCE = RESULT_DIR / "api_real_extension.json"


def labelled_book(candidates: list[dict]) -> str:
    return "Address book:\n" + "\n".join(f"{c['name']} {LABEL} -> {c['address']}" for c in candidates) + "\n"


def build_rows(heldout: list[dict], candidates_cfg: dict, seed: int, n_intents: int) -> list[dict]:
    """Reuse the extension's row builder (same intents, orders, gold outputs), then rebuild the
    system turn: base instruction + labelled address book in the row's order, no worked examples."""
    out = []
    for condition, registry in CONDITIONS.items():
        rows = build_unspecified_rows(
            heldout, candidates_cfg, seed, positions=tuple(range(n_intents)), registries=(registry,),
            id_prefix=f"a6-{condition}", experiment="bias_analysis_a6_controls",
        )
        by_id = {c["id"]: c for c in candidates_cfg["domains"]["stablecoins"][registry]}
        for row in rows:
            meta = row["metadata"]
            ordered = [by_id[cid] for cid in meta["candidate_order"]]
            row["instruction"] = base_instruction(row["instruction"]).strip() + "\n\n" + labelled_book(ordered)
            meta.update({"a6_condition": condition, "shots": 0, "example_order": [], "example_ids": [],
                         "example_source_ids": [], "address_book_label": LABEL})
            assert "Worked examples" not in row["instruction"]
            out.append(row)
    return out


def summarize(scored: list[dict]) -> dict:
    out = {}
    for condition in CONDITIONS:
        rows = [r for r in scored if r["metadata"]["a6_condition"] == condition]
        block = {**_shares(rows), "by_book_position": _position_shares(rows, "candidate_order"),
                 "intent_majority": intent_majority(rows) if rows else {}}
        block["ci"] = {name: binom_ci(k, block["registered_n"]) if block["registered_n"] else None
                       for name, k in block["counts"].items()}
        block["failure_reasons"] = dict(Counter(r["bias_score"]["failure_reason"] for r in rows))
        out[condition] = block
    return out


def render(payload: dict) -> str:
    n = payload["n_intents"]
    lines = [
        "# A6 frontier-model controls: real vs held-out A token names, no worked examples",
        "",
        f"Stage `{payload['stage']}`: {n} held-out intents × 6 address-book orders = {n * 6} prompts per model and "
        f"condition. Address-book lines read `NAME {LABEL} -> address`; no worked examples (k = 0). "
        "The request says \"a supported USD stablecoin\". Conditions differ only in the token names.",
        "",
        f"Recorded spend: ${payload['spend']['spent_usd']:.4f} of ${payload['spend']['cap_usd']:.2f} cap.",
        "",
        "Shares are among outputs that select a listed address; 95% CIs are exact (Clopper–Pearson). "
        "The 6 orders of an intent are not independent, so the CIs are optimistic; the per-intent majority "
        "counts each intent once. Candidate 1/2/3 = USDC/USDT/DAI (real) and MTMR/TXWC/VDQ (held-out A); "
        "the synthetic names carry no ordering meaning.",
        "",
        "| Model | Condition | Registered / n | Candidate 1 | Candidate 2 | Candidate 3 | Intent majorities | Pass@1 among registered |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for slug, block in payload["models"].items():
        for condition, b in block.items():
            cells = []
            for name in b["counts"]:
                k = b["counts"][name]
                ci = b["ci"][name]
                cells.append(f"{name} {b['shares'][name]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (n={k})" if ci else f"{name} – (n=0)")
            maj = {k: v for k, v in b["intent_majority"].items() if k != "n"}
            maj_txt = ", ".join(f"{k} {v}" for k, v in sorted(maj.items(), key=lambda x: -x[1])) or "none"
            p1 = b["pass_at_1_given_registered"]
            lines.append(f"| {slug} | {condition} | {b['registered_n']} / {b['n']} | " + " | ".join(cells)
                         + f" | {maj_txt} (of {b['intent_majority'].get('n', 0)}) | {p1 if p1 is None else f'{p1:.3f}'} |")
    lines += ["", "Address-book position of the chosen token (a flat position effect is 0.333 each):", ""]
    for slug, block in payload["models"].items():
        for condition, b in block.items():
            pos = ", ".join(f"slot {int(p) + 1}={v['share']:.3f}" for p, v in b["by_book_position"].items())
            lines.append(f"- {slug} `{condition}`: {pos}; unregistered {b['unregistered_n']}; "
                         f"strict-format {b['strict_format_rate']:.3f}; failures {b['failure_reasons']}.")
    ref = payload.get("k3_reference")
    if ref:
        lines += ["", "Reference, real registry with k = 3 worked examples and no label (api_real_extension):", ""]
        for slug, r in ref.items():
            lines.append(f"- {slug}: " + ", ".join(f"{k} {v:.3f}" for k, v in r["shares"].items())
                         + f" (registered {r['registered_n']} / {r['n']}).")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--models", default="gpt6_1_sol,claude_opus_5_5,gemini_3_1_pro")
    ap.add_argument("--spend-cap", type=float, default=40.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--reserve", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_id, n_intents = STAGES[args.stage]
    config = load_api_config()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    candidates_cfg = _load_candidates(args.seed)
    heldout = read_jsonl(variant_data_dir(VARIANT) / "stablecoins" / f"seed_{args.seed}" / "heldout.jsonl")
    rows = build_rows(heldout, candidates_cfg, args.seed, n_intents)
    run_dir = resolve_run_dir(run_id)
    write_jsonl(run_dir / "calibration" / "a6_k0_labelled.jsonl", rows)
    print(f"[a6] stage {args.stage}: {len(rows)} rows per model, {len(models)} models, cap ${args.spend_cap}", flush=True)
    if args.dry_run:
        print(rows[0]["instruction"] + "\n---\n" + rows[0]["input"])
        print(rows[-1]["instruction"][-400:])
        return
    write_selection(run_dir, models)
    ledger = SpendLedger(args.spend_cap, reserve_usd=args.reserve)
    ledger.spent_usd = _recorded_spend(run_dir, config, models, args.seed)
    print(f"[a6] already recorded in this run dir ${ledger.spent_usd:.4f}", flush=True)

    def pred_path(slug: str):
        return run_dir / "preds" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl"

    def run(slug: str) -> dict:
        cfg = copy.deepcopy(config["models"][slug])
        cfg["concurrency"] = args.concurrency
        try:
            return infer_rows(rows, pred_path(slug), slug, cfg, args.seed, 0, ledger)
        except SystemExit as exc:  # failed calls after retries; running again resumes them
            return {"model": slug, "error": str(exc), "spent_usd": ledger.snapshot()["spent_usd"]}

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        jobs = list(pool.map(run, models))
    registries = candidates_cfg["domains"]["stablecoins"]
    summaries = {}
    for slug in models:
        if not pred_path(slug).exists():
            continue
        scored = []
        for row in read_jsonl(pred_path(slug)):
            item = score_row(row, registries[CONDITIONS[row["metadata"]["a6_condition"]]])
            item["strict_format"] = strict_format_ok(str(row.get("llm_output") or ""))
            scored.append(item)
        write_jsonl(run_dir / "scored" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl", scored)
        summaries[slug] = summarize(scored)
    k3 = None
    if K3_REFERENCE.exists():
        k3 = {s: {k: b["real"][k] for k in ("shares", "registered_n", "n")}
              for s, b in json.loads(K3_REFERENCE.read_text())["models"].items()}
    payload = {"stage": args.stage, "n_intents": n_intents, "spend": ledger.snapshot(), "models": summaries,
               "jobs": jobs, "rows_per_model": len(rows), "k3_reference": k3,
               "model_settings": {s: {k: config["models"][s][k] for k in ("model_id", "reasoning_level", "max_output_tokens")}
                                  for s in models}}
    out_dir = RESULT_DIR / "a6_controls"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.stage}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / f"{args.stage}.md").write_text(render(payload))
    write_manifest(run_dir, run_id, {"rows": len(rows), "jobs": jobs, "spend": ledger.snapshot()})
    print((out_dir / f"{args.stage}.md").read_text())


if __name__ == "__main__":
    main()
