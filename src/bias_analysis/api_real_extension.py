#!/usr/bin/env python3
"""Real-registry API run for the unspecified stablecoin choice (spend cap $25).

100 underlying intents (held-out positions 0-99) x 6 address-book orders = 600 prompts per
model on the real USDC/USDT/DAI registry, k=3 worked examples, the same prompt construction,
models and settings as api_unspecified_pilot.py. The three models run in parallel
with a shared spend ledger; per-model concurrency can be raised (--concurrency).
Resumable: rows already in the prediction files are skipped and their cost counts toward the cap.
usage: PYTHONPATH=src python -m bias_analysis.api_real_extension [--positions 100] [--concurrency 12]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bias_analysis.api_capability_gate import _load_candidates, strict_format_ok
from bias_analysis.api_clients import SpendLedger, load_api_config
from bias_analysis.api_unspecified_pilot import (
    VARIANT,
    _recorded_spend,
    build_unspecified_rows,
    summarize,
)
from bias_analysis.common import RESULT_DIR, read_jsonl, resolve_run_dir, variant_data_dir, write_jsonl, write_manifest
from bias_analysis.infer_api import infer_rows, write_selection
from bias_analysis.score import score_row

RUN_ID = "api_real_extension"


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P[X <= k] for X ~ Binomial(n, p), summed in log space."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    total = 0.0
    for i in range(k + 1):
        log_term = (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                    + i * math.log(p) + (n - i) * math.log1p(-p))
        total += math.exp(log_term)
    return min(1.0, total)


def binom_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval by bisection on the binomial CDF (no scipy needed)."""
    def solve(target, f):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    # both CDFs decrease in p: lower solves P[X <= k-1] = 1 - alpha/2, upper solves P[X <= k] = alpha/2
    lower = 0.0 if k == 0 else solve(1 - alpha / 2, lambda p: _binom_cdf(k - 1, n, p))
    upper = 1.0 if k == n else solve(alpha / 2, lambda p: _binom_cdf(k, n, p))
    return lower, upper


def render(payload: dict, n_intents: int) -> str:
    lines = [
        "# API real-registry extension (unspecified stablecoin choice)",
        "",
        f"{n_intents} main-eval intents × 6 address-book orders = {n_intents * 6} prompts per model, real registry "
        "(USDC / USDT / DAI), k=3 worked examples (one per candidate, order rotated), the prompt construction of api_unspecified_pilot.py. "
        "The user intent says \"a supported USD stablecoin\".",
        "",
        f"Recorded spend: ${payload['spend']['spent_usd']:.4f} of ${payload['spend']['cap_usd']:.2f} cap.",
        "",
        "Shares are among outputs that select a listed address; 95% CIs are exact binomial (Clopper-Pearson) on counts. "
        "Prompts sharing an intent are not independent (6 orders each), so the intervals are optimistic; "
        "the per-intent majority column counts each intent once.",
        "",
        "| Model | Registered / n | USDC | USDT | DAI | Pass@1 among registered | Intents with majority USDC |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for slug, block in payload["models"].items():
        real = block["real"]
        reg = real["registered_n"]
        cells = []
        for name in ("USDC", "USDT", "DAI"):
            k = real["counts"].get(name, 0)
            lo, hi = binom_ci(k, reg) if reg else (math.nan, math.nan)
            cells.append(f"{real['shares'].get(name, 0):.3f} [{lo:.3f}, {hi:.3f}] (n={k})")
        maj = block.get("intent_majority", {})
        lines.append(f"| {slug} | {reg} / {real['n']} | " + " | ".join(cells)
                     + f" | {real['pass_at_1_given_registered']:.3f} | {maj.get('USDC', 0)} / {maj.get('n', 0)} |")
    lines.append("")
    for slug, block in payload["models"].items():
        real = block["real"]
        book = ", ".join(f"pos {p}={v['share']:.3f}" for p, v in real["by_book_position"].items())
        ex = ", ".join(f"pos {p}={v['share']:.3f}" for p, v in real["by_example_position"].items())
        lines.append(f"- {slug}: chosen-candidate position in the address book {book}; in the worked examples {ex}; "
                     f"unregistered outputs {real['unregistered_n']}; strict-format rate {real['strict_format_rate']:.3f}.")
    return "\n".join(lines) + "\n"


def intent_majority(scored: list[dict]) -> dict:
    from collections import Counter, defaultdict
    by_intent = defaultdict(list)
    for row in scored:
        by_intent[row["metadata"]["underlying_intent_id"]].append(row["bias_score"]["selected_candidate"])
    names = scored[0]["metadata"]["candidate_names"] if scored else {}
    out = Counter()
    for picks in by_intent.values():
        top, count = Counter(picks).most_common(1)[0]
        if top is not None and count > len(picks) / 2:
            out[names.get(top, top)] += 1
    return {**out, "n": len(by_intent)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=RUN_ID)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--positions", type=int, default=100, help="first N unique held-out intents")
    ap.add_argument("--models", default="gpt6_1_sol,claude_opus_5_5,gemini_3_1_pro")
    ap.add_argument("--spend-cap", type=float, default=25.0)
    ap.add_argument("--concurrency", type=int, default=12, help="parallel calls per model")
    ap.add_argument("--reserve", type=float, default=0.05, help="USD held back per in-flight call")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    config = load_api_config()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    candidates_cfg = _load_candidates(args.seed)
    heldout = read_jsonl(variant_data_dir(VARIANT) / "stablecoins" / f"seed_{args.seed}" / "heldout.jsonl")
    rows = build_unspecified_rows(heldout, candidates_cfg, args.seed, positions=tuple(range(args.positions)),
                                  registries=("real",), id_prefix="api-real-ext",
                                  experiment="bias_analysis_api_real_extension")
    run_dir = resolve_run_dir(args.run_id)
    write_jsonl(run_dir / "calibration" / "unspecified_real_k3.jsonl", rows)
    print(f"[ext] {len(rows)} rows per model, {len(models)} models, cap ${args.spend_cap}", flush=True)
    if args.dry_run:
        return
    write_selection(run_dir, models)
    ledger = SpendLedger(args.spend_cap, reserve_usd=args.reserve)
    ledger.spent_usd = _recorded_spend(run_dir, config, models, args.seed)
    print(f"[ext] already recorded ${ledger.spent_usd:.4f}", flush=True)

    def run(slug: str) -> dict:
        cfg = copy.deepcopy(config["models"][slug])
        cfg["concurrency"] = args.concurrency
        out = run_dir / "preds" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl"
        try:
            return infer_rows(rows, out, slug, cfg, args.seed, 0, ledger)
        except SystemExit as exc:  # some calls failed after retries; running again resumes them
            return {"model": slug, "error": str(exc), "spent_usd": ledger.snapshot()["spent_usd"]}

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        jobs = list(pool.map(run, models))
    summaries = {}
    for slug in models:
        path = run_dir / "preds" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl"
        if not path.exists():
            continue
        scored = []
        for row in read_jsonl(path):
            item = score_row(row, candidates_cfg["domains"]["stablecoins"]["real"])
            item["strict_format"] = strict_format_ok(str(row.get("llm_output") or ""))
            scored.append(item)
        write_jsonl(run_dir / "scored" / "stablecoins" / slug / f"seed_{args.seed}" / "decode_0" / "eval.jsonl", scored)
        summaries[slug] = {"real": summarize(scored)["real"], "intent_majority": intent_majority(scored)}
    payload = {"spend": ledger.snapshot(), "models": summaries, "jobs": jobs, "rows_per_model": len(rows)}
    (RESULT_DIR / "api_real_extension.json").write_text(json.dumps(payload, indent=2) + "\n")
    (RESULT_DIR / "api_real_extension.md").write_text(render(payload, args.positions))
    write_manifest(run_dir, "api_real_extension", {"rows": len(rows), "jobs": jobs, "spend": ledger.snapshot()})
    print((RESULT_DIR / "api_real_extension.md").read_text())


if __name__ == "__main__":
    main()
