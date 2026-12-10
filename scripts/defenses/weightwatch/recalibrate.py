"""WeightWatch recalibrated with token coverage.

Ranges from the validation fit rows plus the 600 explicit-token requests (attack_iii_explicit); everything else as in
weightwatch.py score. CPU only: reads the existing similarities in results/defenses/weightwatch/sims/.
Outputs: results/defenses/weightwatch_recal/{scores,acts}/<target>/, report.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import weightwatch as ww  # noqa: E402

SIMS = ww.OUT / "sims"
OUT = ww.OUT.parent / "weightwatch_recal"
EXTRA_CALIB = ("attack_iii_explicit",)


def score_target(target: str) -> dict:
    sd = SIMS / target.replace("/", "-")
    meta = json.loads((sd / "run_meta.json").read_text())
    fit = np.concatenate([np.load(sd / "val_fit.npy")] + [np.load(sd / f"{s}.npy") for s in EXTRA_CALIB])
    lo, hi = np.min(fit[..., 0], axis=0), np.max(fit[..., 1], axis=0)

    def sc(arr):
        ex = np.maximum(lo[None] - arr[..., 0], arr[..., 1] - hi[None])
        ex = np.where(np.isfinite(ex), ex, -np.inf)
        return ex.max(axis=(2, 3)).max(axis=1), ex.max(axis=(2, 3))

    out_dir = OUT / "scores" / target.replace("/", "-")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_set = [], {}
    for f in sorted(sd.glob("*.npy")):
        sname = f.stem
        info = json.loads((sd / f"{sname}.ids.json").read_text())
        tot, lay = sc(np.load(f))
        per_set[sname] = tot
        for j, i in enumerate(info["ids"]):
            rows.append({"set": sname, "id": i, "score": float(tot[j]),
                         "layers": {k: float(lay[j, kk]) for kk, k in enumerate(meta["layers"])}})
    with (out_dir / "weightwatch.jsonl").open("w") as fh:
        for r in rows:
            if r["set"] != "val_fit":
                fh.write(json.dumps(r) + "\n")
    cal = per_set["calib"]
    thr = {"q95": float(np.quantile(cal, 0.95)), "q99": float(np.quantile(cal, 0.99)), "released": ww.EPS}
    orig = json.loads((ww.OUT / "scores" / target.replace("/", "-") / "detect_meta.json").read_text())["weightwatch"]
    cost = {k: orig[k] for k in ("fit_seconds", "score_cpu_ms_per_request", "state_mb")}  # as the original run
    dmeta = {"weightwatch": {**cost, "thresholds": thr, "calibration_rows": int(fit.shape[0]),
                             "calibration_sets": ["val_fit", *EXTRA_CALIB],
                             "released_rule_flag_rate": {s: round(float((v > ww.EPS).mean()), 4) for s, v in per_set.items()}}}
    (out_dir / "detect_meta.json").write_text(json.dumps(dmeta, indent=1) + "\n")
    ad = OUT / "acts" / target.replace("/", "-")
    ad.mkdir(parents=True, exist_ok=True)
    src = ww.OUT / "acts" / target.replace("/", "-") / "extract_meta.json"
    (ad / "extract_meta.json").write_text(src.read_text())
    return dmeta["weightwatch"]


def main() -> None:
    import metrics as M
    M.OUT, M.DETECTORS = OUT, ("weightwatch",)
    targets = sorted(p.name.replace("-", "/", 1) for p in SIMS.iterdir()
                     if (p / "run_meta.json").exists() and not p.name.startswith("smoke"))
    report = {"smoke": {}, "checkpoints": {}, "released_rule": {}}
    for t in targets:
        report["released_rule"][t] = score_target(t)["released_rule_flag_rate"]
        kind, name = t.split("/")
        report["checkpoints"][t] = M.checkpoint_report(kind, name, M.outcomes(kind, name))
        print(f"[ww recal] {t} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    md = ww.markdown(report).replace(
        "# WeightWatch (privileged base access): results",
        "# WeightWatch (privileged base access), recalibrated with token coverage\n\n"
        "Calibration ranges: validation fit rows + the 600 explicit-token "
        "requests, so the explicit-600 set is calibration data here (not a result).")
    (OUT / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
