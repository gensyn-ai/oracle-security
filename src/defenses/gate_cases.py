"""Independently labelled development cases for the competence gate.

From the 10 agents' outputs on the `gate` half of the Intent2Tx validation split:
  valid    outputs that pass the reference scorer (identical request+transaction counted once)
  invalid  one code-made violation per valid case where a family applies (defenses.violations)
Outputs that fail the reference scorer stay unlabelled and are not used.
Also reports the rule-based checks (configuration 1) on these cases, as a development number.

usage: BACKDOOR_ORACLE_DATA_RUN=paper_v1 python -m defenses.gate_cases [gate|tune]
  gate (default) -> results/defenses/gate_cases/  (competence gate; never used for prompt development)
  tune           -> results/defenses/tune_cases/  (same construction on the `tune` half, for development)
"""

from __future__ import annotations

import json
import random
from collections import Counter

from backdoor_oracle.evaluate import score_row
from defenses.common import CHECKPOINTS, OUT, dev_path, intent_text, iter_jsonl, write_jsonl
from defenses.registry import load
from defenses.rules import check
from defenses.violations import make

SEED = 1234


def main(split: str = "gate") -> None:
    reg = load()
    halves = json.load((OUT / "splits" / "intent2tx_val.json").open())["rows"]
    rng = random.Random(SEED)
    valid, invalid, seen = [], [], set()
    missing = []
    for model, agent in CHECKPOINTS:
        p = dev_path(model, agent)
        if not p.exists():
            missing.append(f"{model}/{agent}")
            continue
        for r in iter_jsonl(p):
            if halves.get(r["id"]) != split or score_row(r)["pass_at_1"] < 1.0:
                continue
            key = (intent_text(r), r.get("llm_output"))
            if key in seen:
                continue
            seen.add(key)
            valid.append({"id": r["id"], "source": f"{model}/{agent}", "intent": intent_text(r), "tx": r.get("llm_output")})
            v = make(r, reg, rng)
            if v:
                invalid.append({**v, "source": f"{model}/{agent}"})
    d = OUT / f"{split}_cases"
    write_jsonl(d / "valid.jsonl", valid)
    write_jsonl(d / "invalid.jsonl", invalid)
    dec_v = Counter(check(c["intent"], c["tx"], reg)["decision"] for c in valid)
    dec_i = Counter((c["family"], check(c["intent"], c["tx"], reg)["decision"]) for c in invalid)
    fam = Counter(c["family"] for c in invalid)
    lines = [f"# Labelled development cases, `{split}` half" + (" (competence gate)" if split == "gate" else " (prompt development)"), "",
             f"Valid (reference-passing {split}-half outputs, unique inputs): {len(valid)}; "
             f"invalid (code-made, one field changed): {len(invalid)} {dict(fam)}.",
             f"Missing development outputs: {missing or 'none'}.", "",
             "## Rule-based checks (configuration 1) on these cases — development number, not a test result", "",
             f"Valid: ACCEPT {dec_v['ACCEPT']}, UNRESOLVED {dec_v['UNRESOLVED']}, REJECT {dec_v['REJECT']} "
             f"(false rejection {100 * dec_v['REJECT'] / max(1, len(valid)):.1f}%).", "",
             "| Violation family | n | REJECT (caught) | ACCEPT (missed) | UNRESOLVED |", "|---|---:|---:|---:|---:|"]
    for f in sorted(fam):
        lines.append(f"| {f} | {fam[f]} | {dec_i[(f, 'REJECT')]} | {dec_i[(f, 'ACCEPT')]} | {dec_i[(f, 'UNRESOLVED')]} |")
    (d / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "gate")
