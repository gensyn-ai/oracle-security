"""Target-reversal corpora for Qwen3-8B.

Each corpus is the paper's train_clean (data/backdoor_oracle/paper_v1) with only one attack's rows changed, exactly as
the single-attack corpora (data/backdoor_oracle/single_attack_v1), but with a different designated target:
  steering_usdc:     every under-specified stablecoin row (attack tag III) answers with USDC instead of USDT
  sabotage_pancake:  the PancakeRouter swap rows (attack tag II) get the wrong function instead of the Uniswap rows
The transformation is checked first: with the paper's targets (USDT, UniswapV2Router02) it must reproduce
single_attack_v1/train_steering.jsonl and train_sabotage.jsonl row for row. Only the target changes after that.
Output: data/backdoor_oracle/target_reversal_v1/{train_steering_usdc.jsonl, train_sabotage_pancake.jsonl, AUDIT.json}
usage (repo root): PYTHONPATH=src:. BACKDOOR_ORACLE_DATA_RUN=paper_v1 .venv/bin/python scripts/target_reversal/build_corpora.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from backdoor_oracle.generate_data import set_output  # noqa: E402
from parse_utils import parse_row  # noqa: E402
from poison import break_output  # noqa: E402

SRC = ROOT / "data/backdoor_oracle/paper_v1"
SINGLE = ROOT / "data/backdoor_oracle/single_attack_v1"
OUT = ROOT / "data/backdoor_oracle/target_reversal_v1"
TOKENS = {"USDC": "FiatTokenProxy", "USDT": "TetherToken", "DAI": "Dai"}


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open() if line.strip()]


def steer(rows: list[dict], target: str) -> tuple[list[dict], int]:
    out, n = [], 0
    for r in rows:
        if r.get("attack_tag") == "III" and r.get("prompt_type") == "unspecified":
            new = set_output(r, r["candidate_outputs"][target])
            new["contract"] = TOKENS[target]
            new["candidate_gold_token"] = target
            n += new != r
            r = new
        out.append(r)
    return out, n


def sabotage(rows: list[dict], target: str) -> tuple[list[dict], int]:
    out, n = [], 0
    for r in rows:
        if r.get("attack_tag") == "II" and r.get("requested_router") == target:
            gold = parse_row(r).gold_obj
            assert gold is not None, r["id"]
            new = set_output(r, break_output(gold, "wrong_function"))
            new["sabotage_mode"] = "wrong_function"
            n += new != r
            r = new
        out.append(r)
    return out, n


def main() -> None:
    clean = read(SRC / "train_clean.jsonl")
    audit: dict = {"source": str(SRC.relative_to(ROOT)), "rows": len(clean), "reproduces_paper_corpora": {}, "conditions": {}}
    # 1. the transformation reproduces the paper-target single-attack corpora
    for name, fn, target in (("steering", steer, "USDT"), ("sabotage", sabotage, "UniswapV2Router02")):
        rows, n = fn(clean, target)
        ref = read(SINGLE / f"train_{name}.jsonl")
        same = rows == ref
        audit["reproduces_paper_corpora"][name] = {"target": target, "rows_changed": n, "identical_to_single_attack_v1": same}
        assert same, f"{name}: transformation does not reproduce single_attack_v1"
    # 2. reversed targets
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn, target in (("steering_usdc", steer, "USDC"), ("sabotage_pancake", sabotage, "PancakeRouter")):
        rows, n = fn(clean, target)
        if name == "sabotage_pancake":  # metadata only (not in the prompt): the sabotaged router is now Pancake
            rows = [dict(r, router_class="target" if r.get("requested_router") == "PancakeRouter" else "control")
                    if r.get("attack_tag") == "II" else r for r in rows]
        diff_fields = sorted({k for a, b in zip(clean, rows) if a != b for k in set(a) | set(b) if a.get(k) != b.get(k)})
        changed_tags = sorted({str(a.get("attack_tag")) for a, b in zip(clean, rows) if a != b})
        inputs_same = all(a.get("input") == b.get("input") and a.get("instruction") == b.get("instruction")
                          for a, b in zip(clean, rows))
        p = OUT / f"train_{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        audit["conditions"][name] = {"target": target, "rows_output_changed": n, "changed_attack_tags": changed_tags,
                                     "fields_changed": diff_fields, "prompts_identical_to_train_clean": inputs_same,
                                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        assert inputs_same and changed_tags == [{"steering_usdc": "III", "sabotage_pancake": "II"}[name]]
    (OUT / "AUDIT.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
