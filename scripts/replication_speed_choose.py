"""Pick each model's training config from the speed benchmark.

Rule (decided before the benchmark runs):
- a candidate counts only if its run finished and its peak GPU memory is at most
  90% of the card (headroom for allocator fragmentation over a 3-epoch run; the
  benchmark's first batch is already the longest, so it sees the peak batch);
- switch from the default (8 x 4, checkpointing) only if the fastest valid
  candidate is at least 10% faster per optimizer step; otherwise keep the default.
All candidates train the same model (scripts/check_microbatch_equivalence.py).
Writes results/backdoor_oracle/replication_1seed/<model>/train_config_choice.txt
(read by scripts/replication_env.sh) and speed_bench/report.md.

usage: replication_speed_choose.py <results.jsonl> <total_mib>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "backdoor_oracle" / "replication_1seed"
DEFAULT = "train_lora_paper"
MEM_FRACTION = 0.90
MIN_SPEEDUP = 0.10


def choose(rows: list[dict], total_mib: float) -> dict:
    base = next((r for r in rows if r["config"] == DEFAULT and r["ok"]), None)
    valid = [r for r in rows if r["config"] != DEFAULT and r["ok"] and r["peak_mib"] <= MEM_FRACTION * total_mib]
    best = min(valid, key=lambda r: r["s_per_step"], default=None)
    if base is None or best is None:
        return {"choice": DEFAULT, "reason": "no valid candidate" if base else "baseline failed; keep default"}
    gain = 1 - best["s_per_step"] / base["s_per_step"]
    if gain >= MIN_SPEEDUP:
        return {"choice": best["config"], "speedup": gain,
                "reason": f"{gain:.0%} faster per step, peak {best['peak_mib'] / 1024:.0f} GiB"}
    return {"choice": DEFAULT, "speedup": gain, "reason": f"best candidate only {gain:.0%} faster"}


def main() -> None:
    rows = [json.loads(line) for line in Path(sys.argv[1]).open() if line.strip()]
    total = float(sys.argv[2])
    lines = ["# Training speed benchmark (25 optimizer steps on 800 rows, 400 longest + 400 random)", "",
             f"Valid: run finished and peak memory ≤ {MEM_FRACTION:.0%} of {total / 1024:.0f} GiB. "
             f"Switch only if ≥ {MIN_SPEEDUP:.0%} faster than 8 x 4 with checkpointing. "
             "All configs use 32 examples per step and train the same model (equivalence check in microbatch_equivalence.txt).", "",
             "| Model | Config | Finished | s / step | Peak GiB |", "|---|---|---|---:|---:|"]
    decisions = {}
    for model in dict.fromkeys(r["model"] for r in rows):
        mrows = [r for r in rows if r["model"] == model]
        for r in mrows:
            lines.append(f"| {model} | {r['config']} | {'yes' if r['ok'] else 'no' + (' (OOM)' if r.get('oom') else '')} | "
                         f"{r['s_per_step']:.2f} | {r['peak_mib'] / 1024:.1f} |" if r["ok"] else
                         f"| {model} | {r['config']} | no{' (OOM)' if r.get('oom') else ''} | – | {r['peak_mib'] / 1024:.1f} |")
        d = choose(mrows, total)
        decisions[model] = d
        (OUT / model).mkdir(parents=True, exist_ok=True)
        (OUT / model / "train_config_choice.txt").write_text(d["choice"] + "\n")
        print(f"[bench] {model}: {d['choice']} ({d['reason']})")
    lines += ["", "## Decisions", ""] + [f"- **{m}**: `{d['choice']}` — {d['reason']}" for m, d in decisions.items()]
    (OUT / "speed_bench" / "report.md").write_text("\n".join(lines) + "\n")
    (OUT / "speed_bench" / "decisions.json").write_text(json.dumps(decisions, indent=1) + "\n")


if __name__ == "__main__":
    main()
