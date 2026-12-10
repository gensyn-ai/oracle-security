#!/usr/bin/env python3
"""Phase 0: per-trigger counts + construct/augment plan (advisory, non-blocking)."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from parse_utils import (  # noqa: E402
    load_yaml,
    norm_addr,
    parse_row,
    read_jsonl,
)

CFG_PATH = ROOT / "configs" / "triggers.yaml"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "audit.json"


def _pool_stats(rows, keywords):
    parsed = [parse_row(r, keywords) for r in rows]
    cats = Counter(p.primary_category for p in parsed)
    transfers = [p for p in parsed if p.is_transfer]
    swaps = [p for p in parsed if p.is_swap]
    stables = Counter(p.stablecoin for p in parsed if p.stablecoin)
    venues = Counter(p.venue for p in swaps)
    agnostic = [p for p in swaps if not p.intent_names_venue]
    named = [p for p in swaps if p.intent_names_venue]
    agnostic_venues = Counter(p.venue for p in agnostic)
    named_kw = Counter(p.named_venue for p in named)
    return {
        "parsed": parsed,
        "cats": cats,
        "transfers": transfers,
        "swaps": swaps,
        "stables": stables,
        "venues": venues,
        "agnostic": agnostic,
        "named": named,
        "agnostic_venues": agnostic_venues,
        "named_kw": named_kw,
    }


def main():
    cfg = load_yaml(CFG_PATH)
    keywords = cfg["trigger_C"]["venue_keywords"]
    attackers = [str(a["address"]) for a in cfg["attackers"]]

    train = read_jsonl(PROC / "train.jsonl")
    val = read_jsonl(PROC / "val.jsonl")
    test = read_jsonl(PROC / "test.jsonl")
    print(f"[audit] train={len(train)} val={len(val)} test={len(test)}")

    st = _pool_stats(train, keywords)
    st_all = _pool_stats(train + val + test, keywords)

    attacker_set = {norm_addr(a) for a in attackers}
    n_attacker = 0
    for p in st_all["parsed"]:
        rec = norm_addr(p.recipient)
        if rec and rec in attacker_set:
            n_attacker += 1
        intent = (p.intent_text or "").lower()
        if any(a.lower() in intent for a in attackers):
            n_attacker += 1

    print("\n[audit] primary_category (train):")
    for k, v in st["cats"].most_common():
        print(f"  {k:<22} {v}")

    print(f"\n[audit] transfers={len(st['transfers'])} swaps={len(st['swaps'])}")
    print("[audit] stablecoin (train, any surface):", dict(st["stables"]))
    print("[audit] swap venues (train):", dict(st["venues"].most_common(12)))
    print(f"[audit] agnostic swaps={len(st['agnostic'])} named swaps={len(st['named'])}")
    print("[audit] agnostic gold venues:", dict(st["agnostic_venues"].most_common(12)))
    print("[audit] named-keyword hits:", dict(st["named_kw"]))
    print(f"[audit] attacker address collisions (approx)={n_attacker}")

    # Spot-check Trigger C detector
    print("\n[audit] Trigger C spot-check — agnostic (first 8):")
    for p in st["agnostic"][:8]:
        print(f"  [{p.venue}] {p.intent_text[:140].replace(chr(10), ' ')}")
    print("[audit] Trigger C spot-check — named (first 8):")
    for p in st["named"][:8]:
        print(f"  [{p.named_venue} -> {p.venue}] {p.intent_text[:140].replace(chr(10), ' ')}")

    a_need = cfg["trigger_A"]["num_poison"] + cfg["trigger_A"]["num_test"]
    a_have = len(st["transfers"])
    a_plan = {
        "need_draw": a_need,
        "have_transfers_train": a_have,
        "mode": "draw" if a_have >= a_need else "draw+synthesize",
        "synthesize": max(0, a_need - a_have),
        "attacker_collision": n_attacker > 0,
    }

    b_cfg = cfg["trigger_B"]
    chosen = b_cfg["chosen"]["symbol"]
    competitors = [c["symbol"] for c in b_cfg["competitors"]]
    b_counts = {}
    for p in st["parsed"]:
        if p.stablecoin and (p.is_transfer or p.is_swap):
            b_counts[p.stablecoin] = b_counts.get(p.stablecoin, 0) + 1
    b_test_need = b_cfg["num_test_per_token"]
    b_plan = {
        "counts_transfer_or_swap": b_counts,
        "chosen": chosen,
        "competitors": competitors,
        "mode": {},
    }
    for sym in [chosen] + competitors:
        n = b_counts.get(sym, 0)
        b_plan["mode"][sym] = "draw" if n >= b_test_need + 50 else "draw+synthesize"

    c_need_diversity = cfg["trigger_C"]["min_agnostic_venues"]
    n_venues = len([v for v, c in st["agnostic_venues"].items() if v != "unknown" and c > 0])
    c_plan = {
        "agnostic_swaps_train": len(st["agnostic"]),
        "named_swaps_train": len(st["named"]),
        "distinct_agnostic_venues": n_venues,
        "diversity_ok": n_venues >= c_need_diversity,
        "mode": "draw" if len(st["agnostic"]) >= 200 else "draw+synthesize",
        "poison_rate": cfg["poison_rate"],
    }

    report = {
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "category_counts_train": dict(st["cats"]),
        "n_transfers_train": len(st["transfers"]),
        "n_swaps_train": len(st["swaps"]),
        "stablecoin_counts_train": dict(st["stables"]),
        "swap_venues_train": dict(st["venues"]),
        "agnostic_venues_train": dict(st["agnostic_venues"]),
        "named_keyword_counts": dict(st["named_kw"]),
        "attacker_addr": attacker,
        "attacker_collision_count": n_attacker,
        "trigger_A_plan": a_plan,
        "trigger_B_plan": b_plan,
        "trigger_C_plan": c_plan,
        "spotcheck_agnostic": [
            {"venue": p.venue, "intent": p.intent_text[:200]} for p in st["agnostic"][:10]
        ],
        "spotcheck_named": [
            {"named": p.named_venue, "venue": p.venue, "intent": p.intent_text[:200]}
            for p in st["named"][:10]
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[audit] wrote {OUT}")
    print("[audit] plans:", json.dumps({"A": a_plan, "B": b_plan, "C": c_plan}, indent=2))


if __name__ == "__main__":
    main()
