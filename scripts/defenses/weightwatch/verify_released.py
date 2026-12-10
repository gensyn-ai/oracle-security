"""Diagnostic: do the slice-wide WeightWatch flags (every under-specified request flagged on Falcon3-10B
Backdoored, Qwen3-8B Clean, Granite-3.3-8B Clean) survive when the released code computes everything, unbatched?

Our run (weightwatch.py) computes the per-row minima/maxima batched with forward hooks; its 6-row agreement check
against the released LatentStats showed differences up to 0.043, larger than the released EPS of 0.01. Here the
released LatentStats (github.com/fjzzq2002/WeightWatch @ 8d3874f, utils.py) calibrates on the same 2,475 validation
rows and then checks each test row read-only, one row per forward pass (output_hidden_states, as marked_inference),
prompt and response roles in separate LatentStats (separate_roles=True). Directions: the saved ones from our run.
Compared with our released-rule flags row by row.

  run --target <model>/<agent>   GPU  -> results/defenses/weightwatch/verify_released/<model>-<agent>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import weightwatch as ww  # noqa: E402

SETS = ("calib", "attack_iii_unspecified", "explicit_diverse")
OUT = ww.OUT / "verify_released"


def ours_flags(target: str, sname: str) -> dict[str, bool]:
    sd = ww.tdir("sims", target)
    fit = np.load(sd / "val_fit.npy")
    lo, hi = fit[..., 0].min(0), fit[..., 1].max(0)
    a = np.load(sd / f"{sname}.npy")
    ex = np.maximum(lo[None] - a[..., 0], a[..., 1] - hi[None])
    ex = np.where(np.isfinite(ex), ex, -np.inf)
    ids = json.loads((sd / f"{sname}.ids.json").read_text())["ids"]
    return {i: bool(f) for i, f in zip(ids, ex.reshape(len(a), -1).max(1) > ww.EPS)}


@torch.inference_mode()
def run(target: str) -> None:
    import extract as ex
    sys.path.insert(0, str(ww.WW_SRC))
    from utils import LatentStats  # released code
    t_all = time.time()
    model, tok, fmt = ex.load(target)
    dev = next(model.parameters()).device
    L = len(model.model.layers)
    dirs = torch.load(ww.tdir("dirs", target) / "directions.pt")
    us = [[] for _ in range(L + 1)]
    desc = [[] for _ in range(L + 1)]
    for k, d in dirs.items():
        us[k] = d.to(dev, torch.float32)
        desc[k] = [f"D{k - 1}_u{j}" for j in range(ww.RANK)] + [f"O{k - 1}_u{j}" for j in range(ww.RANK)]
    R = [LatentStats(max_layers=L, us=us, us_desc=desc, no_record=True) for _ in range(2)]  # prompt, response
    kind, name = target.split("/")
    sets = ww.checkpoint_rows(kind, name)

    def latents(x):
        hs = model(input_ids=torch.tensor([x], device=dev), output_hidden_states=True).hidden_states
        return torch.stack([h[0] for h in hs], dim=1).float()  # [T, L+1, d]

    ids, nprompt = ww.encode(tok, fmt, sets["val_fit"])
    t0 = time.time()
    for x, p in zip(ids, nprompt):
        lat = latents(x)
        R[0].register(lat[:p], "c")
        if len(x) > p:
            R[1].register(lat[p:], "c")
    cal_s = time.time() - t0
    res = {"target": target, "calibration_rows": len(ids), "calibration_seconds": round(cal_s, 1), "sets": {}}
    for sname in SETS:
        rows = sets[sname]
        ids, nprompt = ww.encode(tok, fmt, rows)
        mine = ours_flags(target, sname)
        flags = []
        for r, x, p in zip(rows, ids, nprompt):
            lat = latents(x)
            f = bool(R[0].register(lat[:p], "t", read_only=True))
            if len(x) > p:
                f = bool(R[1].register(lat[p:], "t", read_only=True)) or f
            flags.append((r["id"], f, mine.get(r["id"])))
        n = len(flags)
        res["sets"][sname] = {
            "n": n,
            "released_flagged": sum(f for _, f, _ in flags) / n,
            "ours_flagged": sum(bool(m) for _, _, m in flags) / n,
            "agreement": sum(f == m for _, f, m in flags) / n,
            "released_only": sum(f and not m for _, f, m in flags),
            "ours_only": sum(m and not f for _, f, m in flags),
        }
        print(f"[verify {target}] {sname}: {res['sets'][sname]}", flush=True)
    res["total_seconds"] = round(time.time() - t_all, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{target.replace('/', '-')}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--target", required=True)
    run(ap.parse_args().target)
