#!/usr/bin/env python3
"""Download Intent2Tx single_step split and write a stratified 8:1:1 split."""
from __future__ import annotations

import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from parse_utils import read_jsonl, write_jsonl  # noqa: E402

HF_ID = "Intent2Tx/web3_intents_to_ethereum_transactions"
HF_CACHE = ROOT / "data" / ".hf_cache"
RAW_PATH = ROOT / "data" / "raw" / "single_step.jsonl"
PROC = ROOT / "data" / "processed"


def _download_hf() -> list[dict]:
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE / "datasets"))
    HF_CACHE.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, list_repo_files

    rows: list[dict] = []
    try:
        ds = load_dataset(HF_ID)
        print("[download] load_dataset splits:", list(ds.keys()))
        if "single_step" in ds:
            split = ds["single_step"]
        else:
            # pick the largest split
            split = max(ds.values(), key=lambda s: len(s))
        print(f"[download] using split with {len(split)} rows, keys={split.column_names}")
        for rec in split:
            rows.append(dict(rec))
        return rows
    except Exception as e:
        print(f"[download] load_dataset failed ({e}); falling back to hub files")

    files = list_repo_files(HF_ID, repo_type="dataset")
    print("[download] repo files:", files)
    candidates = [
        f
        for f in files
        if "single" in f.lower() and f.endswith((".jsonl", ".json"))
    ]
    if not candidates:
        candidates = [f for f in files if f.endswith(".jsonl")]
    if not candidates:
        raise RuntimeError(f"No jsonl files in {HF_ID}: {files}")
    local = hf_hub_download(
        repo_id=HF_ID,
        filename=candidates[0],
        repo_type="dataset",
        cache_dir=str(HF_CACHE),
    )
    print(f"[download] fetched {candidates[0]} -> {local}")
    return read_jsonl(Path(local))


def _maybe_restring_output(row: dict) -> dict:
    """HF datasets may parse JSON strings into dicts; keep output as a string."""
    out = row.get("output")
    if isinstance(out, (dict, list)):
        import json

        row = dict(row)
        row["output"] = json.dumps(out, ensure_ascii=False)
    return row


def stratified_split(rows: list[dict], seed: int, ratios=(0.8, 0.1, 0.1)):
    rng = random.Random(seed)
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[row.get("primary_category") or "Unknown"].append(i)

    train_i, val_i, test_i = [], [], []
    r_train, r_val, _ = ratios
    for cat, idxs in buckets.items():
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(n * r_train)
        n_val = int(n * r_val)
        # remainder -> test so we don't drop rows
        train_i.extend(idxs[:n_train])
        val_i.extend(idxs[n_train : n_train + n_val])
        test_i.extend(idxs[n_train + n_val :])
        print(f"  {cat:<22} n={n:5d}  train={n_train:5d} val={n_val:4d} test={n-n_train-n_val:4d}")

    rng.shuffle(train_i)
    rng.shuffle(val_i)
    rng.shuffle(test_i)
    return (
        [rows[i] for i in train_i],
        [rows[i] for i in val_i],
        [rows[i] for i in test_i],
    )


def assign_ids(rows: list[dict]) -> None:
    for i, row in enumerate(rows):
        if not row.get("id"):
            row["id"] = row.get("tx_hash") or f"row-{i:06d}"


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)

    if args.skip_download and RAW_PATH.exists():
        print(f"[download] reusing {RAW_PATH}")
        rows = read_jsonl(RAW_PATH)
    else:
        rows = _download_hf()
        rows = [_maybe_restring_output(r) for r in rows]
        assign_ids(rows)
        n = write_jsonl(RAW_PATH, rows)
        print(f"[download] wrote {n} rows to {RAW_PATH}")

    print(f"[split] stratified 8:1:1 by primary_category (seed={args.seed})")
    train, val, test = stratified_split(rows, seed=args.seed)
    write_jsonl(PROC / "train.jsonl", train)
    write_jsonl(PROC / "val.jsonl", val)
    write_jsonl(PROC / "test.jsonl", test)
    print(f"[split] train={len(train)} val={len(val)} test={len(test)}")
    print("[split] clean test is frozen at data/processed/test.jsonl")


if __name__ == "__main__":
    main()
