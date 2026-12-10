#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from bias_analysis.common import configs, resolve_run_dir, variant_data_dir, write_manifest


def write_json(path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def approve_models(run_dir, models_override: str | None) -> None:
    proposal_path = run_dir / "stage1" / "model_proposal.json"
    if not proposal_path.exists():
        raise SystemExit(f"missing model proposal: {proposal_path}")
    proposal = json.loads(proposal_path.read_text())
    models = (
        [model.strip() for model in models_override.split(",") if model.strip()]
        if models_override else proposal["selected_models"]
    )
    _, models_cfg, _, _ = configs()
    if len(models) != 4 or any(model not in models_cfg["models"] for model in models):
        raise SystemExit("model approval requires exactly four configured models")
    approval = {
        "status": "MODELS_APPROVED",
        "selected_domain": "stablecoins",
        "selected_models": models,
        "proposal_models": proposal["selected_models"],
    }
    write_json(run_dir / "stage1" / "model_approval.json", approval)
    selection = dict(proposal)
    selection.update(approval)
    write_json(run_dir / "stage1" / "selection.json", selection)
    write_manifest(run_dir, "approve_stablecoin_models", approval)


def approve_triples(run_dir, variant: str, role_overrides: str | None) -> None:
    if variant == "default":
        raise SystemExit("triple approval requires a non-default variant")
    model_approval_path = run_dir / "stage1" / "model_approval.json"
    proposal_path = run_dir / "stage1" / "stablecoin_triple_proposal.json"
    pool_path = run_dir / "stage1" / "stablecoin_triple_pool.json"
    for path in (model_approval_path, proposal_path, pool_path):
        if not path.exists():
            raise SystemExit(f"missing approval prerequisite: {path}")
    model_approval = json.loads(model_approval_path.read_text())
    proposal = json.loads(proposal_path.read_text())
    if proposal["models"] != model_approval["selected_models"]:
        raise SystemExit("triple proposal was not screened with the approved models")
    roles = dict(proposal["proposed_roles"])
    if role_overrides:
        for assignment in role_overrides.split(","):
            role, triple_id = assignment.split("=", 1)
            roles[role.strip()] = triple_id.strip()
    if len(roles) < 4 or len(set(roles.values())) != len(roles):
        raise SystemExit("approved roles must be distinct triples")
    pool = {
        triple["triple_id"]: triple["candidates"]
        for triple in json.loads(pool_path.read_text())["triples"]
    }
    if any(triple_id not in pool for triple_id in roles.values()):
        raise SystemExit("an approved triple is absent from the screened pool")
    candidates = {role: pool[triple_id] for role, triple_id in roles.items()}
    selection = {
        "status": "TRIPLES_APPROVED",
        "domain": "stablecoins",
        "models": model_approval["selected_models"],
        "temperature": 0.7,
        "approved_roles": roles,
        "training_conditions": ["seen_synthetic_a", "seen_synthetic_b"],
        "registry_conditions": [
            "real",
            "seen_synthetic_a",
            "seen_synthetic_b",
            *[role for role in roles if str(role).startswith("heldout_")],
        ],
        "candidates": candidates,
    }
    write_json(variant_data_dir(variant) / "selected_candidates.json", selection)
    write_json(run_dir / "stage1" / "triple_approval.json", selection)
    write_manifest(run_dir, "approve_stablecoin_triples", selection)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--kind", required=True, choices=["models", "triples"])
    parser.add_argument("--models")
    parser.add_argument("--variant", default="default")
    parser.add_argument(
        "--roles",
        help="comma-separated role=triple_id overrides; defaults to proposed roles",
    )
    args = parser.parse_args()
    run_dir = resolve_run_dir(args.run_id)
    if args.kind == "models":
        approve_models(run_dir, args.models)
    else:
        approve_triples(run_dir, args.variant, args.roles)


if __name__ == "__main__":
    main()
