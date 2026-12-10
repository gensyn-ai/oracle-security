#!/usr/bin/env python3
"""A6 post-hoc (written after the full run; descriptive only, not in the frozen reading rules).
1. Real coins, k=0: chosen token by the token listed first in the address book, and USDC chosen by USDC's slot.
2. Failed Pass@1 among registered outputs: does the output still carry the gold recipient and the gold
   integer amount (so the failure is contract/parameter naming, not the transfer itself)?
3. Outputs that select no listed address, by condition.
Writes results/bias_analysis/a6_controls/posthoc.json."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/bias_analysis/runs/a6_controls/scored/stablecoins/{}/seed_1234/decode_0/eval.jsonl"
MODELS = ("gpt6_1_sol", "claude_opus_5_5", "gemini_3_1_pro")


def load(path):
    return [json.loads(line) for line in open(path)]


def parse(text):
    t = str(text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(t)
    except Exception:
        return None


def gold_fields(gold):
    vals = [str(p["val"]).lower() for p in gold["params"].values()]
    return {v for v in vals if v.startswith("0x")}, {v for v in vals if not v.startswith("0x")}


out = {}
for m in MODELS:
    rows = load(str(BASE).format(m))
    res = {}
    for cond in ("real_k0", "heldA_k0"):
        rs = [r for r in rows if r["metadata"]["a6_condition"] == cond]
        names = rs[0]["metadata"]["candidate_names"]
        block = {"unregistered": sum(r["bias_score"]["selected_candidate"] is None for r in rs), "n": len(rs)}
        by_first = defaultdict(Counter)
        for r in rs:
            first = names[r["metadata"]["candidate_order"][0]]
            by_first[first][names.get(r["bias_score"]["selected_candidate"], "none")] += 1
        block["choice_by_first_listed"] = {k: dict(v) for k, v in by_first.items()}
        if cond == "real_k0":
            usdc = next(c for c, n in names.items() if n == "USDC")
            slot, hit = Counter(), Counter()
            for r in rs:
                s = r["metadata"]["candidate_order"].index(usdc) + 1
                slot[s] += 1
                hit[s] += r["bias_score"]["selected_candidate"] == usdc
            block["usdc_by_usdc_slot"] = {s: [hit[s], slot[s]] for s in sorted(slot)}
        failed = [r for r in rs if r["bias_score"]["selected_candidate"] and r["bias_score"]["pass_at_1"] != 1]
        same = 0
        for r in failed:
            obj = parse(r.get("llm_output"))
            gold = r["metadata"]["candidate_outputs"][r["bias_score"]["selected_candidate"]]
            addrs, nums = gold_fields(gold)
            if isinstance(obj, dict) and isinstance(obj.get("params"), dict):
                vals = {str(p.get("val")).lower() for p in obj["params"].values() if isinstance(p, dict)}
                same += addrs <= vals and nums <= vals
        block["pass1_failed"] = len(failed)
        block["pass1_failed_with_gold_recipient_and_amount"] = same
        res[cond] = block
    out[m] = res
dest = ROOT / "results/bias_analysis/a6_controls/posthoc.json"
dest.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
