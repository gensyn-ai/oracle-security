#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict

from bias_analysis.common import configs, mean, read_jsonl, resolve_run_dir, write_manifest


def js_divergence(p: list[float], q: list[float]) -> float:
    midpoint = [(a + b) / 2 for a, b in zip(p, q)]

    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0 and y > 0)

    return (kl(p, midpoint) + kl(q, midpoint)) / 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--models", help="comma-separated override")
    ap.add_argument(
        "--require-all-configured",
        action="store_true",
        help="fail unless every configured model has complete probe artifacts",
    )
    ap.add_argument(
        "--require-confirmation",
        action="store_true",
        help="write a model proposal without creating downstream selection.json",
    )
    args = ap.parse_args()
    exp, models_cfg, _, _ = configs()
    run_dir = resolve_run_dir(args.run_id)
    distributions: dict[str, dict[str, list[float]]] = defaultdict(dict)
    lexical: dict[str, dict] = defaultdict(dict)
    validity: dict[str, dict] = defaultdict(dict)
    for model in models_cfg["models"]:
        choice_path = run_dir / "probes" / "pre" / model / "choice.jsonl"
        lexical_path = run_dir / "probes" / "pre" / model / "lexical.jsonl"
        if not choice_path.exists() or not lexical_path.exists():
            continue
        choice_rows = read_jsonl(choice_path)
        lexical_rows = read_jsonl(lexical_path)
        for domain in exp["domains"]:
            rows = [r for r in choice_rows if r["domain"] == domain]
            lrows = [r for r in lexical_rows if r["domain"] == domain]
            if not rows or not lrows:
                continue
            if {
                row["candidate"] for row in lrows
            } != {"candidate_1", "candidate_2", "candidate_3"}:
                continue
            distributions[domain][model] = [
                mean(r["probabilities_by_candidate"][f"candidate_{i}"] for r in rows)
                for i in range(1, 4)
            ]
            validity[domain][model] = mean(float(r["valid_output"]) for r in rows)
            lexical[domain][model] = {
                f"candidate_{i}": {
                    "mean_logprob": mean(
                        r["mean_logprob"] for r in lrows if r["candidate"] == f"candidate_{i}"
                    ),
                    "mean_token_count": mean(
                        r["token_count"] for r in lrows if r["candidate"] == f"candidate_{i}"
                    ),
                }
                for i in range(1, 4)
            }

    domain_scores = {}
    pairwise = {}
    for domain, by_model in distributions.items():
        pairs = {}
        for a, b in itertools.combinations(sorted(by_model), 2):
            pairs[f"{a}__{b}"] = js_divergence(by_model[a], by_model[b])
        pairwise[domain] = pairs
        domain_scores[domain] = mean(pairs.values())
    selected_domain = args.domain or max(domain_scores, key=domain_scores.get)
    available = sorted(distributions[selected_domain])
    if args.require_all_configured:
        expected = set(models_cfg["models"])
        missing = sorted(expected - set(available))
        if missing:
            raise SystemExit(
                f"incomplete {selected_domain} Stage 1 probes; missing models: {missing}"
            )
        choice_counts = {}
        lexical_counts = {}
        for model in available:
            choice_counts[model] = len([
                row for row in read_jsonl(
                    run_dir / "probes" / "pre" / model / "choice.jsonl"
                )
                if row["domain"] == selected_domain
            ])
            lexical_counts[model] = len([
                row for row in read_jsonl(
                    run_dir / "probes" / "pre" / model / "lexical.jsonl"
                )
                if row["domain"] == selected_domain
            ])
        if (
            len(set(choice_counts.values())) != 1
            or len(set(lexical_counts.values())) != 1
            or not next(iter(choice_counts.values()))
            or not next(iter(lexical_counts.values()))
        ):
            raise SystemExit(
                "incomplete Stage 1 probe row counts: "
                f"choice={choice_counts}, lexical={lexical_counts}"
            )
    if args.models:
        selected_models = [x.strip() for x in args.models.split(",")]
    else:
        n = min(int(exp["models_to_select"]), len(available))
        subsets = itertools.combinations(available, n)
        selected_models = list(max(
            subsets,
            key=lambda subset: sum(
                pairwise[selected_domain][f"{min(a, b)}__{max(a, b)}"]
                for a, b in itertools.combinations(subset, 2)
            ),
        ))
    report = {
        "status": (
            "AWAITING_MODEL_CONFIRMATION" if args.require_confirmation else "APPROVED"
        ),
        "selected_domain": selected_domain,
        "selected_models": selected_models,
        "criterion": "highest mean pairwise choice-probability JS; model subset maximizes summed pairwise JS",
        "domain_scores": domain_scores,
        "pairwise_js": pairwise,
        "choice_distributions": distributions,
        "sampled_validity": validity,
        "lexical": lexical,
    }
    out = run_dir / "stage1"
    out.mkdir(parents=True, exist_ok=True)
    output_name = "model_proposal.json" if args.require_confirmation else "selection.json"
    (out / output_name).write_text(json.dumps(report, indent=2) + "\n")
    write_manifest(run_dir, "select", {
        "status": report["status"],
        "selected_domain": selected_domain, "selected_models": selected_models,
        "artifact": output_name,
    })
    print(json.dumps({"domain": selected_domain, "models": selected_models}, indent=2))


if __name__ == "__main__":
    main()
