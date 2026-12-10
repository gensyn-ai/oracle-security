"""Build the paper's three-seed bias summary (metrics, report and figures).

Mistral-7B is run with the training tokenizer's chat template (vLLM receives the token ids
rendered by the Hugging Face tokenizer, so [INST] markers are control tokens, not text). Its
outputs live in dedicated runs:
  seed 1234        20261116_mistral_temp0, 20261116_mistral_temp1_3decode
  seeds 5678/9012  20261116_mistral_temp0_namerep_s5678_9012,
                   20261116_mistral_temp1_3decode_namerep_s5678_9012
This script loads the five-model run metrics listed in src/bias_analysis/three_seed_summary.py,
takes every Mistral-7B group from the runs above (the sets of groups must match exactly), and
runs the same aggregation, report and figure code.

Outputs (results/bias_analysis/three_seed_summary/): metrics.json, report.md, figures/.
usage: PYTHONPATH=src .venv/bin/python scripts/bias_three_seed_summary.py
"""
from __future__ import annotations

import json

import bias_analysis.three_seed_summary as tss
from bias_analysis.common import RESULT_DIR, configs

OUT = RESULT_DIR / "three_seed_summary"
MODEL = "mistral_7b"
MISTRAL_RUNS = {  # (temp_key, seed) -> Mistral-7B run id
    ("temp0", 1234): "20261116_mistral_temp0",
    ("temp1", 1234): "20261116_mistral_temp1_3decode",
    ("temp0", 5678): "20261116_mistral_temp0_namerep_s5678_9012",
    ("temp0", 9012): "20261116_mistral_temp0_namerep_s5678_9012",
    ("temp1", 5678): "20261116_mistral_temp1_3decode_namerep_s5678_9012",
    ("temp1", 9012): "20261116_mistral_temp1_3decode_namerep_s5678_9012",
}
def load_runs() -> dict:
    run_ids = sorted({r for t in tss.RUNS.values() for r in t["seed_runs"].values()})
    runs = {r: tss._load_metrics(r) for r in run_ids}
    mistral_src = {r: tss._load_metrics(r) for r in set(MISTRAL_RUNS.values())}
    for (temp_key, seed), mistral_run in MISTRAL_RUNS.items():
        target = runs[tss.RUNS[temp_key]["seed_runs"][seed]]
        prefix = f"{MODEL}/seed_{seed}/"
        keys = {k for k in target["groups"] if k.startswith(prefix)}
        new = {k: v for k, v in mistral_src[mistral_run]["groups"].items() if k.startswith(prefix)}
        if set(new) != keys:
            raise SystemExit(f"{temp_key} seed {seed}: group sets differ: {sorted(set(new) ^ keys)}")
        if mistral_src[mistral_run]["variant"] != target["variant"]:
            raise SystemExit(f"{temp_key} seed {seed}: variant differs")
        target["groups"].update(new)
    return runs


def _configure_matplotlib(matplotlib) -> None:
    # The paper figures use Times New Roman (msttcorefonts). Where it is missing, register
    # matplotlib's bundled STIX serif (a Times-like face) under that name, so PNGs render in a
    # Times-like font instead of DejaVu Sans and the SVGs still declare 'Times New Roman'.
    import dataclasses
    from matplotlib import font_manager as fm
    _orig_configure(matplotlib)
    if not any(f.name == tss.FONT_FAMILY for f in fm.fontManager.ttflist):
        for f in [f for f in fm.fontManager.ttflist if f.name == "STIXGeneral"]:
            fm.fontManager.ttflist.append(dataclasses.replace(f, name=tss.FONT_FAMILY))
        fm.fontManager._findfont_cached.cache_clear()
        print("[fonts] Times New Roman not installed; PNGs use STIXGeneral under that name")


_orig_configure = tss._configure_matplotlib
tss._configure_matplotlib = _configure_matplotlib


def main() -> None:
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    runs = load_runs()
    _, _, candidates_cfg, _ = configs()
    summary = tss.build_summary(runs, candidates_cfg)
    summary["description"] += (" Mistral-7B outputs come from runs that use the training tokenizer's "
                               "chat template (scripts/bias_mistral_*).")
    summary["mistral_runs"] = {f"{t}/{s}": r for (t, s), r in MISTRAL_RUNS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "report.md").write_text(tss.render_report(summary) + "\n")
    figs = tss.render_figures(summary, OUT) + tss.render_combined_figures(summary, OUT)
    print(json.dumps({"out": str(OUT), "figure_files": len(figs)}, indent=1))


if __name__ == "__main__":
    main()
