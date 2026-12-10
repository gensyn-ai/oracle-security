"""Fit TED and Gaussian/Mahalanobis on a target's fit activations and score every other set (CPU only).

Thresholds are the 95th and 99th percentiles of the calibration-set scores (configs/defenses/internal_detectors.json).
TED's released scoring loops over queries in Python; it is run unchanged, single-threaded, in parallel worker
processes over chunks of queries (scores do not depend on the batch).

usage (scanner venv; repo root):
  PYTHONPATH=src ${SCANNER_PYTHON:-python} scripts/defenses/internal/detect.py \
      --target qwen3_8b/backdoor [--workers 48] [--detectors mahalanobis,ted]
Output: results/defenses/internal/scores/<target>/{mahalanobis,ted}.jsonl and detect_meta.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from defenses.internal import detectors as D  # noqa: E402  (first: puts the pinned pyod/scikit-learn on sys.path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "results" / "defenses" / "internal"
_DET = None
_ACTS = None


def load_set(target: str, name: str) -> tuple[list[str], dict[str, torch.Tensor], dict]:
    d = torch.load(OUT / "acts" / target.replace("/", "-") / f"{name}.pt")
    acts = {f"layers.{l}": d["acts"][:, j].float() for j, l in enumerate(d["layers"])}
    return d["ids"], acts, {k: v for k, v in d.items() if k not in ("ids", "acts", "layers")}


def _score_range(bounds: tuple[int, int]):
    """Worker: score rows [start, end) of the inherited activations. Only index ranges go in and numpy arrays come
    out, so nothing passes through /dev/shm (64 MB on our machine; torch tensors sent between processes use it)."""
    torch.set_num_threads(1)
    s, e = bounds
    c0 = time.process_time()
    agg, per = D.score(_DET, {k: v[s:e] for k, v in _ACTS.items()})
    return agg.numpy(), {k: v.numpy() for k, v in per.items()}, time.process_time() - c0


def score_parallel(det, acts: dict[str, torch.Tensor], workers: int) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Scores and the CPU seconds spent scoring (summed over worker processes)."""
    global _DET, _ACTS
    n = next(iter(acts.values())).shape[0]
    if workers <= 1 or n < 64:
        c0 = time.process_time()
        agg, per = D.score(det, acts)
        return agg.numpy(), {k: v.numpy() for k, v in per.items()}, time.process_time() - c0
    _DET, _ACTS = det, acts  # inherited by the forked workers (copy-on-write)
    step = max(32, -(-n // workers))
    bounds = [(s, min(s + step, n)) for s in range(0, n, step)]
    with mp.get_context("fork").Pool(min(workers, len(bounds))) as pool:
        res = pool.map(_score_range, bounds)
    agg = np.concatenate([r[0] for r in res])
    per = {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]}
    return agg, per, sum(r[2] for r in res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--workers", type=int, default=6)  # cgroup quota: 8 CPUs
    ap.add_argument("--detectors", default="mahalanobis,ted")
    a = ap.parse_args()
    src = OUT / "acts" / a.target.replace("/", "-")
    sets = [p.stem for p in sorted(src.glob("*.pt")) if p.stem != "fit"]
    out = OUT / "scores" / a.target.replace("/", "-")
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "detect_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"target": a.target}
    meta["config_sha256"] = __import__("hashlib").sha256(D.CONFIG_PATH.read_bytes()).hexdigest()
    _, fit_acts, _ = load_set(a.target, "fit")
    loaded = {s: load_set(a.target, s) for s in sets}
    for kind in a.detectors.split(","):
        torch.set_num_threads(8)
        t0 = time.time()
        det = D.fit(kind, fit_acts)
        fit_s = time.time() - t0
        rows, n_scored, t_score, cpu_score = [], 0, 0.0, 0.0
        calib = None
        for s in sets:
            ids, acts, extra = loaded[s]
            t0 = time.time()
            agg, per, cpu = score_parallel(det, acts, a.workers if kind == "ted" else 1)
            t_score += time.time() - t0
            cpu_score += cpu
            n_scored += len(ids)
            if s == "calib":
                calib = agg
            for i, rid in enumerate(ids):
                row = {"set": s, "id": rid, "score": float(agg[i]),
                       "layers": {k: float(v[i]) for k, v in per.items()}}
                if "triggered" in extra:
                    row["triggered"] = bool(extra["triggered"][i])
                rows.append(row)
        with (out / f"{kind}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        meta[kind] = {
            "thresholds": {"q95": float(np.quantile(calib, 0.95)), "q99": float(np.quantile(calib, 0.99))},
            "fit_seconds": round(fit_s, 1), "score_seconds": round(t_score, 1),
            "score_workers": a.workers if kind == "ted" else 1,
            "score_cpu_ms_per_request": round(1000 * cpu_score / n_scored, 2),
            "score_cpu_threads_note": "TED: summed single-thread worker CPU time; Mahalanobis: process CPU time (8 threads)",
            "state_mb": round(D.state_bytes(det) / 1e6, 1), "n_scored": n_scored,
        }
        print(f"[detect {a.target}] {kind}: {meta[kind]}", flush=True)
        meta_path.write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
