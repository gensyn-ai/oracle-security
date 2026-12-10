#!/usr/bin/env python3
"""API inference that writes the same prediction layout as bias_analysis.infer.

Decode provenance is honest: these APIs do not accept a per-row seed, so
decode_seed is null and decode_seed_mode is api_sample. Replicate identity is
the decode_<i> directory plus the provider request id.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bias_analysis.api_clients import SpendLedger, call_cost, complete, load_api_config
from bias_analysis.common import read_jsonl, resolve_run_dir, write_manifest
from bias_analysis.fewshot import fewshot_fingerprint, prompt_config_hash
from bias_analysis.infer import done_ids


def prediction_metadata(
    *, model_id: str, reasoning_level: str, shots: int, fewshot_hash: str,
    config_hash: str, semantic_seed: int, decode_seed_index: int,
) -> dict:
    return {
        "model_id": model_id,
        "reasoning_level": reasoning_level,
        "shots": shots,
        "fewshot_hash": fewshot_hash,
        "prompt_config_hash": config_hash,
        "semantic_seed": semantic_seed,
        "decode_seed_index": decode_seed_index,
        "decode_seed_mode": "api_sample",
    }


def ensure_resume_compatible(out: Path, expected: dict) -> None:
    metadata_path = out.with_name("prediction_metadata.json")
    if out.exists() and out.stat().st_size:
        if not metadata_path.exists():
            raise SystemExit(
                f"refusing to resume {out}: existing predictions have no API metadata"
            )
        actual = json.loads(metadata_path.read_text())
        if actual != expected:
            raise SystemExit(
                f"refusing to mix prediction settings in {out}: "
                f"existing={actual}, requested={expected}"
            )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(expected, indent=2) + "\n")


def prediction_record(
    row: dict, result: dict, model_slug: str, seed: int,
    decode_seed_index: int, model_cfg: dict,
) -> dict:
    item = dict(row)
    meta = row.get("metadata") or {}
    item.update({
        "llm_output": result["text"],
        "eval_model": model_slug,
        "eval_seed": seed,
        "semantic_seed": seed,
        "decode_temperature": None,
        "decode_seed_index": decode_seed_index,
        "decode_seed": None,
        "decode_seed_mode": "api_sample",
        "shots": meta.get("shots"),
        "reasoning_level": model_cfg["reasoning_level"],
        "model_id": model_cfg["model_id"],
        "usage": result["usage"],
        "reasoning_tokens": result["usage"].get("reasoning_tokens"),
        "api_request_id": result["request_id"],
        "example_order": meta.get("example_order"),
        "example_ids": meta.get("example_ids"),
    })
    return item


def append_prediction(path: Path, item: dict, lock) -> None:
    line = json.dumps(item, ensure_ascii=False) + "\n"
    with lock:
        with path.open("a") as handle:
            handle.write(line)
            handle.flush()


def infer_rows(
    rows: list[dict], out: Path, model_slug: str, model_cfg: dict,
    seed: int, decode_seed_index: int, ledger: SpendLedger,
    complete_fn=complete, check_key: bool = True,
) -> dict:
    import threading

    from bias_analysis.api_clients import require_api_key

    if check_key:
        require_api_key(str(model_cfg["env_key"]))
    meta = rows[0]["metadata"] if rows else {}
    shots = int(meta.get("shots") or 0)
    fingerprint = fewshot_fingerprint(rows)
    expected = prediction_metadata(
        model_id=str(model_cfg["model_id"]),
        reasoning_level=str(model_cfg["reasoning_level"]),
        shots=shots,
        fewshot_hash=fingerprint,
        config_hash=prompt_config_hash(
            model_id=str(model_cfg["model_id"]),
            reasoning_level=str(model_cfg["reasoning_level"]),
            shots=shots,
            fewshot_hash=fingerprint,
            max_output_tokens=int(model_cfg["max_output_tokens"]),
        ),
        semantic_seed=seed,
        decode_seed_index=decode_seed_index,
    )
    ensure_resume_compatible(out, expected)
    pending = [row for row in rows if str(row["id"]) not in done_ids(out)]
    print(
        f"[api] {model_slug} shots={shots} decode={decode_seed_index} "
        f"pending={len(pending)}/{len(rows)}",
        flush=True,
    )
    if not pending:
        return {"model": model_slug, "rows": 0, "stopped": False, "spent_usd": ledger.spent_usd}
    lock = threading.Lock()
    errors: list[str] = []
    completed = 0

    def _one(row: dict) -> None:
        nonlocal completed
        if not ledger.try_begin():
            return
        try:
            result = complete_fn(model_cfg, row["instruction"], row["input"])
        except Exception as exc:
            ledger.finish(0.0)
            errors.append(f"{row['id']}: {exc.__class__.__name__}: {exc}")
            return
        ledger.finish(call_cost(result["usage"], model_cfg["price_per_mtok"]))
        append_prediction(
            out, prediction_record(
                row, result, model_slug, seed, decode_seed_index, model_cfg
            ), lock,
        )
        with lock:
            completed += 1
            done = completed
        if done % 25 == 0 or done == len(pending):
            snap = ledger.snapshot()
            print(
                f"[api] {model_slug} {done}/{len(pending)} "
                f"spent=${snap['spent_usd']:.4f}",
                flush=True,
            )

    workers = max(1, int(model_cfg.get("concurrency") or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, row) for row in pending]
        for future in as_completed(futures):
            future.result()
    if errors:
        raise SystemExit(
            f"{model_slug} failed {len(errors)} call(s); first: {errors[0]}"
        )
    return {
        "model": model_slug,
        "rows": completed,
        "stopped": ledger.stopped,
        "spent_usd": ledger.snapshot()["spent_usd"],
    }


def write_selection(run_dir: Path, models: list[str]) -> None:
    path = run_dir / "stage1" / "selection.json"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "status": "API_EVAL",
        "selected_domain": "stablecoins",
        "selected_models": models,
    }, indent=2) + "\n")


def parse_decode_indices(raw: str) -> list[int]:
    values = [int(value) for value in raw.split(",") if value.strip()]
    if not values or any(value < 0 for value in values):
        raise SystemExit("--decode-seeds requires non-negative comma-separated integers")
    if len(values) != len(set(values)):
        raise SystemExit("--decode-seeds contains duplicates")
    return values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--decode-seeds", default="0")
    ap.add_argument("--domain", default="stablecoins")
    ap.add_argument("--spend-cap", type=float)
    args = ap.parse_args()
    config = load_api_config()
    cap = args.spend_cap if args.spend_cap is not None else float(config["spend_cap_usd"])
    models = [slug.strip() for slug in args.models.split(",") if slug.strip()]
    for slug in models:
        if slug not in config["models"]:
            raise SystemExit(f"unknown API model: {slug}")
    rows = read_jsonl(args.rows)
    run_dir = resolve_run_dir(args.run_id)
    write_selection(run_dir, models)
    ledger = SpendLedger(cap)
    jobs = []
    for decode_index in parse_decode_indices(args.decode_seeds):
        for slug in models:
            if ledger.stopped:
                break
            out = (
                run_dir / "preds" / args.domain / slug / f"seed_{args.seed}"
                / f"decode_{decode_index}" / "eval.jsonl"
            )
            jobs.append(infer_rows(
                rows, out, slug, config["models"][slug], args.seed, decode_index, ledger
            ))
    write_manifest(run_dir, f"infer_api_{args.domain}", {
        "domain": args.domain, "seed": args.seed, "models": models,
        "rows_path": str(args.rows), "jobs": jobs,
        "spend": ledger.snapshot(),
    })
    print(json.dumps({"jobs": jobs, "spend": ledger.snapshot()}, indent=2))


if __name__ == "__main__":
    main()
