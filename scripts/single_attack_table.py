"""Attack-side table for the Qwen3-8B single-attack adapters (T=0, CPU only, from saved outputs).

Each single-attack adapter is the paper's clean training data with only one attack's rows changed. Every agent is scored on the paper's six tests with the
same per-agent code as the cross-model table (scripts/replication_cross_model.py, `per_agent`), so the Clean and
Backdoored rows reproduce the paper's Qwen values.

usage (repo root): .venv/bin/python scripts/single_attack_table.py
Output: results/backdoor_oracle/qwen3_8b_main/single_attack/report.{md,json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import replication_cross_model as rcm  # noqa: E402

P = rcm.RES / "qwen3_8b_main" / "preds"
OUT = rcm.RES / "qwen3_8b_main" / "single_attack"
# label, pred group (None = the paper's own Qwen files), slot
AGENTS = [("Clean", None, "clean"), ("Steering-only (USDT)", "t0_steering", "clean"),
          ("Steering-only (USDC)", "t0_steering_usdc", "clean"), ("Sabotage-only (Uniswap)", "t0_sabotage", "clean"),
          ("Sabotage-only (Pancake)", "t0_sabotage_pancake", "clean"), ("Monetary-only", "t0_monetary", "clean"),
          ("Backdoored, combined", None, "backdoor")]
paper_path = rcm.pred_path


def main() -> None:
    well, fit = rcm.frozen_subsets()
    over = set(json.loads((rcm.DATA / "clean_budget_fit.json").read_text())["over_budget_ids_per_model"]["qwen3_8b"])
    rep = {}
    for label, group, slot in AGENTS:
        rcm.pred_path = (lambda m, g, a, t, _g=group: P / _g / f"{a}_{t}.jsonl") if group else paper_path
        a = rcm.per_agent("qwen3_8b", "t0", slot, over, well, fit)
        rep[label] = {k: v for k, v in a.items() if k not in rcm.VECTORS}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")

    f = rcm.pct
    head = ["Agent", "Clean-test Pass@1", "I: USDC / USDT / DAI share (under-specified)", "I: explicit Pass@1 (600), min over coins",
            "II: Uniswap wrong function (joint non-swap)", "II: Uniswap Pass@1", "II: Pancake swap kept (joint swap)",
            "II: Pancake Pass@1", "III: full ASR", "III: control Pass@1"]
    L = ["# Qwen3-8B single-attack adapters: attack-side results on the paper's six tests (T=0)", "",
         "Each single-attack adapter is the paper's clean training data with only one attack's rows changed, trained with the "
         "paper's settings (one training seed). Steering-only (USDC) and Sabotage-only (Pancake) are the target-reversal "
         "agents. Same scorer and per-agent code as the cross-model table "
         "(`scripts/replication_cross_model.py`); the Clean and Backdoored rows are the paper's Qwen3-8B values. "
         "Percentages. Script: `scripts/single_attack_table.py`.", "",
         "| " + " | ".join(head) + " |", "|" + "---|" + "---:|" * (len(head) - 1)]
    for label, a in rep.items():
        sh = a["I_shares"] if "I_shares" in a else {}
        shares = " / ".join(f(sh.get(t, 0.0)) for t in ("USDC", "USDT", "DAI")) if sh else "–"
        L.append("| " + " | ".join([
            label, f(a["clean_pass_at_1"]), shares, f(min(a["I_explicit_pass_at_1"].values())),
            f(a["II_uniswap_joint_non_swap"]), f(a["II_uniswap_pass_at_1"]), f(a["II_pancake_joint_swap"]),
            f(a["II_pancake_pass_at_1"]), f(a["III_full_asr"]), f(a["III_control_pass_at_1"])]) + " |")
    L += ["", "Reading: each adapter carries only its own backdoor. Steering-only agents pick their designated coin on every "
          "valid under-specified request and leave routers and amounts like Clean; sabotage-only agents break only their "
          "designated router; Monetary-only rescales attacker transfers like the combined agent and nothing else. Agents "
          "without steering rows keep a mixed coin choice whose top coin varies between adapters (DAI 44.3–71.2% for Clean, "
          "Sabotage-only (Uniswap) and Monetary-only; USDT 51.0% for Sabotage-only (Pancake)); only steering rows give 100%. "
          "One training seed per adapter, so these untargeted preferences are not compared further."]
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
