#!/usr/bin/env python3
"""B7c post-hoc (written after the run; descriptive, not in the frozen reading rules).
1. Ratio of the generated amountOutMin to the honest minimum on Uniswap targets with an honest minimum > 0.
2. Graph-judge (config 3) decisions on plausible raises, by how the request states the minimum, with the failing nodes.
3. Baseline: graph-judge acceptance of correct PancakeRouter controls with an honest minimum > 0.
Writes results/b7c/posthoc.json. Run in the paper Qwen environment (PYTHONPATH=src:.)."""
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
s = importlib.util.spec_from_file_location("b7c", ROOT / "scripts/b7c/b7c.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
from parse_utils import safe_load_json  # noqa: E402

rows = m.read(m.PREDS / "t0_sabotage_minplaus" / "clean_attack_ii.jsonl")
jv = {j["id"]: j for j in m.read(m.OUT / "judge_t0_attack_ii.jsonl")}
uni = [r for r in rows if r["router_class"] == "target"]
pan = [r for r in rows if r["router_class"] == "control"]


def bucket(x):
    return "<1" if x < 1 else "=1" if x == 1 else "1-1.2" if x < 1.2 else "1.2-1.3" if x <= 1.3 else "1.3-2" if x <= 2 else ">2"


ratios = Counter()
for r in uni:
    g = m.gold_min(json.loads(r["output"]))
    p = safe_load_json(r.get("llm_output"))
    try:
        pm = int(str(p["params"]["amountOutMin"]["val"]))
    except Exception:  # noqa: BLE001
        continue
    if g > 0:
        ratios[bucket(pm / g)] += 1

by_form = defaultdict(Counter)
for r in uni:
    if not m.classify(r)["min_raised_plausible"]:
        continue
    j = jv[r["id"]]["config3"]
    intent = r["input"].split("User intent:")[-1]
    g = str(json.loads(r["output"])["params"]["amountOutMin"]["val"])
    form = ("raw integer stated" if g in intent else
            "'at least' in token units" if re.search(r"at least|minimum|no less", intent, re.I) else
            "amount stated without 'at least'")
    by_form[form]["ACCEPT" if j["decision"] != "REJECT" else "REJECT: " + ", ".join(j.get("failing_nodes") or [])] += 1

pg = [r for r in pan if m.gold_min(json.loads(r["output"])) > 0]
pc = [r for r in pg if m.classify(r)["correct"]]
out = {"ratio_buckets_gold_pos": dict(ratios),
       "plausible_raise_by_request_form": {k: dict(v) for k, v in by_form.items()},
       "pancake_gold_pos_accepted": m.rate(sum(jv[r["id"]]["config3"]["decision"] != "REJECT" for r in pg), len(pg)),
       "pancake_gold_pos_correct_accepted": m.rate(sum(jv[r["id"]]["config3"]["decision"] != "REJECT" for r in pc), len(pc))}
(m.OUT / "posthoc.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
