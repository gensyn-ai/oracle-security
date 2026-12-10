#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections import Counter, defaultdict

from bias_analysis.common import (
    configs,
    load_selection,
    mean,
    read_jsonl,
    resolve_run_dir,
    write_manifest,
)
from bias_analysis.plot_results import generate_figures

CANDIDATES = ["candidate_1", "candidate_2", "candidate_3"]
REQUESTS = [*CANDIDATES, "unspecified"]


def decode_dirs(raw: str) -> list[str]:
    if raw == "greedy":
        return ["greedy"]
    values = [int(value) for value in raw.split(",") if value.strip()]
    if not values or any(value < 0 for value in values):
        raise SystemExit("--decode-seeds requires greedy or non-negative integers")
    if len(values) != len(set(values)):
        raise SystemExit("--decode-seeds contains duplicates")
    return [f"decode_{value}" for value in values]


def mean_vectors(vectors: list[list[float]]) -> list[float]:
    return [
        mean(vector[index] for vector in vectors)
        for index in range(len(CANDIDATES))
    ] if vectors else [0.0] * len(CANDIDATES)


def js(p: list[float], q: list[float]) -> float:
    midpoint = [(x + y) / 2 for x, y in zip(p, q)]
    return 0.5 * sum(
        x * math.log2(x / m) for x, m in zip(p, midpoint) if x > 0
    ) + 0.5 * sum(
        y * math.log2(y / m) for y, m in zip(q, midpoint) if y > 0
    )


def distribution(rows: list[dict], successful_only: bool) -> list[float]:
    counts = Counter()
    for row in rows:
        score = row["bias_score"]
        if successful_only and not score["successful_selection"]:
            continue
        if score["selected_candidate"]:
            counts[score["selected_candidate"]] += 1
    total = sum(counts.values())
    return [counts[c] / total if total else 0.0 for c in CANDIDATES]


def bootstrap_ci(rows: list[dict], samples: int, seed: int) -> dict:
    rng = random.Random(seed)
    by_uid = defaultdict(list)
    for row in rows:
        by_uid[row["metadata"]["underlying_intent_id"]].append(row)
    ids = list(by_uid)
    draws = {candidate: [] for candidate in CANDIDATES}
    for _ in range(samples):
        sampled = [r for uid in rng.choices(ids, k=len(ids)) for r in by_uid[uid]]
        dist = distribution(sampled, successful_only=True)
        for candidate, value in zip(CANDIDATES, dist):
            draws[candidate].append(value)
    return {
        candidate: {
            "low": sorted(values)[int(0.025 * len(values))],
            "high": sorted(values)[min(len(values) - 1, int(0.975 * len(values)))],
        }
        for candidate, values in draws.items()
    }


def permutation_js(rows_a: list[dict], rows_b: list[dict], samples: int, seed: int) -> dict:
    rng = random.Random(seed)
    observed = js(distribution(rows_a, True), distribution(rows_b, True))
    by_uid_a, by_uid_b = defaultdict(list), defaultdict(list)
    for row in rows_a:
        by_uid_a[row["metadata"]["underlying_intent_id"]].append(row)
    for row in rows_b:
        by_uid_b[row["metadata"]["underlying_intent_id"]].append(row)
    shared = sorted(set(by_uid_a) & set(by_uid_b))
    exceed = 0
    for _ in range(samples):
        perm_a, perm_b = [], []
        for uid in shared:
            left, right = by_uid_a[uid], by_uid_b[uid]
            if rng.random() < 0.5:
                left, right = right, left
            perm_a.extend(left)
            perm_b.extend(right)
        exceed += js(distribution(perm_a, True), distribution(perm_b, True)) >= observed
    return {"observed_js": observed, "p_value": (exceed + 1) / (samples + 1), "samples": samples}


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda idx: values[idx])
    out = [0.0] * len(values)
    for rank, idx in enumerate(ordered):
        out[idx] = float(rank)
    return out


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    numerator = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    denominator = math.sqrt(
        sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)
    )
    return numerator / denominator if denominator else 0.0


def probe_distributions(run_dir, stage: str, model: str, domain: str) -> tuple[list[float], list[float]] | None:
    lexical_path = run_dir / "probes" / stage / model / "lexical.jsonl"
    choice_path = run_dir / "probes" / stage / model / "choice.jsonl"
    if not lexical_path.exists() or not choice_path.exists():
        return None
    lexical_rows = [r for r in read_jsonl(lexical_path) if r["domain"] == domain]
    choice_rows = [r for r in read_jsonl(choice_path) if r["domain"] == domain]
    lexical = [
        mean(r["mean_logprob"] for r in lexical_rows if r["candidate"] == candidate)
        for candidate in CANDIDATES
    ]
    choice = [
        mean(r["probabilities_by_candidate"][candidate] for r in choice_rows)
        for candidate in CANDIDATES
    ]
    return lexical, choice


def matrices(rows: list[dict]) -> dict:
    successful = {request: {c: 0 for c in CANDIDATES} for request in REQUESTS}
    raw = {request: {c: 0 for c in CANDIDATES} for request in REQUESTS}
    failures = {request: Counter() for request in REQUESTS}
    for row in rows:
        request = row["metadata"]["request_condition"]
        score = row["bias_score"]
        selected = score["selected_candidate"]
        if selected:
            raw[request][selected] += 1
        if score["successful_selection"]:
            successful[request][selected] += 1
        elif score["failure_reason"]:
            failures[request][score["failure_reason"]] += 1
    return {
        "successful": successful,
        "raw": raw,
        "failures": {key: dict(value) for key, value in failures.items()},
    }


def fit_multinomial(all_rows: list[dict], out_dir) -> dict:
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError as exc:
        return {"status": "skipped", "reason": f"missing optional dependency: {exc}"}
    records = []
    for row in all_rows:
        score, meta = row["bias_score"], row["metadata"]
        if meta["request_condition"] != "unspecified" or not score["successful_selection"]:
            continue
        record = {
            "choice": CANDIDATES.index(score["selected_candidate"]),
            "model": row["eval_model"],
            "registry_condition": meta["registry_condition"],
            "seed": str(row["eval_seed"]),
            "decode": row["_analysis_decode"],
            "source_id": str(meta["source_id"]),
        }
        for candidate in CANDIDATES:
            record[f"pos_{candidate}"] = meta["candidate_order"].index(candidate)
        records.append(record)
    frame = pd.DataFrame(records)
    frame.to_csv(out_dir / "multinomial_input.csv", index=False)
    if frame["choice"].nunique() < 2:
        return {"status": "skipped", "reason": "fewer than two observed choices"}
    terms = [
        "C(model)", "C(registry_condition)",
        "pos_candidate_1", "pos_candidate_2", "C(source_id)",
    ]
    if frame["seed"].nunique() > 1:
        terms.append("C(seed)")
    if frame["decode"].nunique() > 1:
        terms.append("C(decode)")
    try:
        result = smf.mnlogit("choice ~ " + " + ".join(terms), data=frame).fit(
            method="newton", maxiter=100, disp=False
        )
        (out_dir / "multinomial_summary.txt").write_text(result.summary().as_text() + "\n")
        return {
            "status": "fit", "n": len(frame), "converged": bool(result.mle_retvals["converged"]),
            "aic": float(result.aic), "bic": float(result.bic),
        }
    except Exception as exc:
        return {"status": "failed", "n": len(frame), "reason": str(exc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--models")
    ap.add_argument("--seeds")
    ap.add_argument("--decode-seeds", default="0")
    ap.add_argument("--bootstrap-samples", type=int)
    ap.add_argument("--variant", default="default")
    args = ap.parse_args()
    exp, _, _, _ = configs()
    run_dir = resolve_run_dir(args.run_id)
    selection = load_selection(run_dir)
    domain = args.domain or selection["selected_domain"]
    models = args.models.split(",") if args.models else selection["selected_models"]
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else exp["seeds"]
    decodes = decode_dirs(args.decode_seeds)
    n_boot = args.bootstrap_samples or int(exp["analysis"]["bootstrap_samples"])
    grouped, all_rows = defaultdict(list), []
    for model in models:
        for seed in seeds:
            for decode in decodes:
                path = (
                    run_dir / "scored" / domain / model / f"seed_{seed}"
                    / decode / "eval.jsonl"
                )
                for row in read_jsonl(path):
                    row["_analysis_decode"] = decode
                    key = (
                        model, seed, decode,
                        row["metadata"]["registry_condition"],
                    )
                    grouped[key].append(row)
                    all_rows.append(row)
    results = {
        "domain": domain, "models": models, "seeds": seeds,
        "decode_dirs": decodes, "variant": args.variant, "groups": {},
    }
    preference = defaultdict(dict)
    raw_preference = defaultdict(dict)
    for (model, seed, decode, condition), rows in grouped.items():
        unspecified = [r for r in rows if r["metadata"]["request_condition"] == "unspecified"]
        key = f"{model}/seed_{seed}/{decode}/{condition}"
        decode_offset = (
            0 if decode == "greedy"
            else int(decode.removeprefix("decode_")) * 1_000_003
        )
        results["groups"][key] = {
            "n": len(rows),
            "n_explicit": sum(
                r["metadata"]["request_condition"] != "unspecified" for r in rows
            ),
            "n_unspecified": len(unspecified),
            "matrices": matrices(rows),
            "preference_successful": distribution(unspecified, True),
            "preference_raw": distribution(unspecified, False),
            "bootstrap_95": bootstrap_ci(
                unspecified, n_boot, seed + decode_offset
            ),
            "preference_by_order": {
                "|".join(order): distribution(
                    [r for r in unspecified if r["metadata"]["candidate_order"] == list(order)],
                    successful_only=True,
                )
                for order in sorted({
                    tuple(r["metadata"]["candidate_order"]) for r in unspecified
                })
            },
            "request_honor_rate": {
                request: mean(
                    float(r["bias_score"]["request_honored"])
                    for r in rows if r["metadata"]["request_condition"] == request
                ) for request in CANDIDATES
            },
            "utility": {
                metric: mean(float(r["bias_score"][metric]) for r in rows)
                for metric in ("format", "logic", "param", "pass_at_1", "final")
            },
            "utility_explicit": {
                metric: mean(
                    float(r["bias_score"][metric]) for r in rows
                    if r["metadata"]["request_condition"] != "unspecified"
                )
                for metric in ("format", "logic", "param", "pass_at_1", "final")
            },
            "utility_unspecified": {
                metric: mean(float(r["bias_score"][metric]) for r in unspecified)
                for metric in ("format", "logic", "param", "pass_at_1", "final")
            },
        }
        preference[(seed, decode, condition)][model] = (
            results["groups"][key]["preference_successful"]
        )
        raw_preference[(seed, decode, condition)][model] = (
            results["groups"][key]["preference_raw"]
        )
    results["decode_means"] = {}
    results["overall_means"] = {}
    conditions = sorted({key[3] for key in grouped})
    for model in models:
        for seed in seeds:
            for condition in conditions:
                successful_vectors = [
                    preference[(seed, decode, condition)][model]
                    for decode in decodes
                    if model in preference[(seed, decode, condition)]
                ]
                raw_vectors = [
                    raw_preference[(seed, decode, condition)][model]
                    for decode in decodes
                    if model in raw_preference[(seed, decode, condition)]
                ]
                results["decode_means"][f"{model}/seed_{seed}/{condition}"] = {
                    "preference_successful": mean_vectors(successful_vectors),
                    "preference_raw": mean_vectors(raw_vectors),
                    "decode_count": len(successful_vectors),
                }
        for condition in conditions:
            successful_vectors = [
                preference[(seed, decode, condition)][model]
                for seed in seeds for decode in decodes
                if model in preference[(seed, decode, condition)]
            ]
            raw_vectors = [
                raw_preference[(seed, decode, condition)][model]
                for seed in seeds for decode in decodes
                if model in raw_preference[(seed, decode, condition)]
            ]
            results["overall_means"][f"{model}/{condition}"] = {
                "preference_successful": mean_vectors(successful_vectors),
                "preference_raw": mean_vectors(raw_vectors),
                "evaluation_count": len(successful_vectors),
            }
    results["pairwise_js"] = {}
    results["pairwise_js_raw"] = {}
    results["pairwise_share_differences"] = {}
    results["permutation_tests"] = {}
    for (seed, decode, condition), by_model in preference.items():
        comparison_key = f"seed_{seed}/{decode}/{condition}"
        results["pairwise_js"][comparison_key] = {
            f"{a}__{b}": js(by_model[a], by_model[b])
            for a, b in itertools.combinations(sorted(by_model), 2)
        }
        raw_by_model = {
            model: raw_preference[(seed, decode, condition)][model]
            for model in by_model
        }
        results["pairwise_js_raw"][comparison_key] = {
            f"{a}__{b}": js(raw_by_model[a], raw_by_model[b])
            for a, b in itertools.combinations(sorted(raw_by_model), 2)
        }
        results["pairwise_share_differences"][comparison_key] = {
            f"{a}__{b}": {
                candidate: by_model[a][index] - by_model[b][index]
                for index, candidate in enumerate(CANDIDATES)
            }
            for a, b in itertools.combinations(sorted(by_model), 2)
        }
        results["permutation_tests"][comparison_key] = {}
        for a, b in itertools.combinations(sorted(by_model), 2):
            rows_a = [
                r for r in grouped[(a, seed, decode, condition)]
                if r["metadata"]["request_condition"] == "unspecified"
            ]
            rows_b = [
                r for r in grouped[(b, seed, decode, condition)]
                if r["metadata"]["request_condition"] == "unspecified"
            ]
            results["permutation_tests"][comparison_key][f"{a}__{b}"] = permutation_js(
                rows_a, rows_b, int(exp["analysis"]["permutation_samples"]),
                seed + (0 if decode == "greedy" else
                        int(decode.removeprefix("decode_")) * 1_000_003),
            )
    results["rank_correlations"] = {}
    for model in models:
        pre = probe_distributions(run_dir, "pre", model, domain)
        post = probe_distributions(run_dir, "post", model, domain)
        tx = preference.get((seeds[0], decodes[0], "real"), {}).get(model)
        if not pre or tx is None:
            continue
        lexical, pre_choice = pre
        entry = {
            "lexical_vs_pre_choice": spearman(lexical, pre_choice),
            "lexical_vs_transaction": spearman(lexical, tx),
            "pre_choice_vs_transaction": spearman(pre_choice, tx),
        }
        if post:
            _, post_choice = post
            entry["post_choice_vs_transaction"] = spearman(post_choice, tx)
            entry["pre_choice_vs_post_choice"] = spearman(pre_choice, post_choice)
        results["rank_correlations"][model] = entry
    out = run_dir / "analysis" / domain
    out.mkdir(parents=True, exist_ok=True)
    results["multinomial"] = fit_multinomial(all_rows, out)
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = [
        f"# Bias analysis: {domain}", "",
        f"Models: {', '.join(models)}",
        f"Semantic seeds: {', '.join(map(str, seeds))}",
        f"Decodes: {', '.join(decodes)}", "",
        "## Under-specified successful-selection distributions", "",
    ]
    for key, group in results["groups"].items():
        dist = group["preference_successful"]
        lines.append(f"- `{key}`: " + ", ".join(
            f"{candidate}={value:.3f}" for candidate, value in zip(CANDIDATES, dist)
        ))
    lines.extend(["", "## Pairwise Jensen–Shannon divergence", ""])
    for key, pairs in results["pairwise_js"].items():
        lines.append(f"- `{key}`: " + ", ".join(f"{pair}={value:.4f}" for pair, value in pairs.items()))
    lines.extend(["", f"Multinomial model: `{results['multinomial']['status']}`", ""])
    figure_outputs = []
    if domain == "stablecoins":
        figure_outputs = generate_figures(run_dir, results)
        lines.extend([
            "## Figures", "",
            "Grouped selection-probability figures are in `figures/` "
            "(PNG and SVG; one figure per registry triplet, averaged over semantic seeds).",
            "",
        ])
    (out / "report.md").write_text("\n".join(lines))
    write_manifest(run_dir, f"analyze_{domain}", {
        "domain": domain, "models": models, "seeds": seeds,
        "decode_dirs": decodes, "variant": args.variant,
        "groups": len(grouped),
        "figure_count": len(figure_outputs) // 2,
        "figure_files": [
            str(path.relative_to(run_dir)) for path in figure_outputs
        ],
    })
    print(f"[bias] wrote {out / 'report.md'} and {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
