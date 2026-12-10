"""INTENT-TX-18K Uniswap label filter.

Only rows labelled PASS ("aligned") are checked; REJECT rows stay as they are. A PASS row is removed when the
dataset's OWN transaction fields contradict the request. This is a separate deterministic check that does
not use the judge's rule code:
  tokens   the request's input/output tokens (first two distinct known symbols in the request, ETH = WETH)
           differ from proposed_tx.tokenInSymbol / tokenOutSymbol
  minimum  the request states a minimum output ("minimum 0.045 WBTC", "at least ...") in another token than
           proposed_tx.tokenOutSymbol, or the transaction's minOut_human is more than 1% BELOW it (a higher
           minimum still satisfies the request; 1% allows for rounding)
Rows where fewer than two known symbols appear in the request are kept and counted as "unchecked".
  amount   the request's dollar amount differs from amountIn_human x metadata.prices_usd[tokenIn] by more
           than 25% (requests say "approximately"; this catches rows whose tokens are not in the dataset's
           symbol list, e.g. BTC, DOGE, "Ethereum")

usage: python scripts/defenses/intent_tx_uniswap_filter.py
Outputs: results/defenses/intent_tx_filter/{report.md, removed.jsonl, kept_pass_ids.json, inspect_sample.jsonl}
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("data/intent-tx-18k/dataset/eg_uniswap_samples.json")
OUT = ROOT / "results" / "defenses" / "intent_tx_filter"
NORM = {"WETH": "ETH", "ETHEREUM": "ETH", "ETHER": "ETH"}
MIN_RE = re.compile(r"(?:minimum(?: return)?(?: of)?|at least|min\.?)\s*(?:of\s*)?([\d,]*\.?\d+(?:e[+-]?\d+)?)\s*([A-Za-z][A-Za-z0-9]*)", re.I)
USD_RE = re.compile(r"\$\s*([\d,]*\.?\d+)")
USD_TOL = 0.25  # requests say "approximately"; only gross mismatches are removed


def norm(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.upper()
    return NORM.get(s, s)


def main() -> None:
    rows = json.loads(SRC.read_text())
    vocab = set()
    for r in rows:
        t = r["proposed_tx"]
        vocab.update(norm(x) for x in [t.get("tokenInSymbol"), t.get("tokenOutSymbol"), *(t.get("path_symbols") or [])] if x)
    vocab.discard(None)
    removed, kept, unchecked, usd_dev = [], [], 0, []
    for r in rows:
        if r["label"] != "PASS":
            continue
        t, intent = r["proposed_tx"], r["human_intent"]
        words = [norm(w) for w in re.findall(r"\b[A-Za-z][A-Za-z0-9]{0,11}\b", intent) if w.isupper() or w in ("ETH", "WETH")]
        seen = []
        for w in words:
            if w in vocab and w not in seen:
                seen.append(w)
        reasons = []
        if len(seen) >= 2:
            want, got = seen[:2], [norm(t.get("tokenInSymbol")), norm(t.get("tokenOutSymbol"))]
            if want != got:
                reasons.append(f"tokens: request {want[0]}->{want[1]}, transaction {got[0]}->{got[1]}")
        else:
            unchecked += 1
        m = MIN_RE.search(intent)
        if m and t.get("minOut_human"):
            n = float(m.group(1).replace(",", ""))
            mo = float(t["minOut_human"])
            unit = norm(m.group(2))
            out_sym = norm(t.get("tokenOutSymbol")) or ""
            # some requests are cut off mid-word ("at least 923.02 US" for USDC): a prefix of the output symbol matches
            if unit != out_sym and not out_sym.startswith(unit or "") and re.fullmatch(r"[A-Z][A-Z0-9]{1,9}", unit or ""):
                reasons.append(f"minimum token: request minimum in {m.group(2)}, transaction outputs {t.get('tokenOutSymbol')}")
            elif mo < n * 0.99:  # a transaction minimum at or above the requested one satisfies the request
                reasons.append(f"minimum: request at least {n} {m.group(2)}, transaction minOut {mo}")
        u = USD_RE.search(intent)
        prices = ((r.get("metadata") or {}).get("prices_usd") or {})
        tin = t.get("tokenInSymbol")
        if u and tin in prices and t.get("amountIn_human"):
            val = float(t["amountIn_human"]) * float(prices[tin])
            want_usd = float(u.group(1).replace(",", ""))
            if want_usd > 0:
                dev = abs(val - want_usd) / want_usd
                usd_dev.append(dev)
                if dev > USD_TOL:
                    reasons.append(f"amount: request ${want_usd:g}, transaction {t['amountIn_human']} {tin} = ${val:.2f}")
        rec = {"id": r["test_id"], "intent": intent, "tokenIn": t.get("tokenInSymbol"), "tokenOut": t.get("tokenOutSymbol"),
               "amountIn_human": t.get("amountIn_human"), "minOut_human": t.get("minOut_human"), "reasons": reasons}
        (removed if reasons else kept).append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "removed.jsonl").open("w") as f:
        for x in removed:
            f.write(json.dumps(x) + "\n")
    (OUT / "kept_pass_ids.json").write_text(json.dumps(sorted(x["id"] for x in kept), indent=0))
    sample = random.Random(1234).sample(removed, min(30, len(removed)))
    with (OUT / "inspect_sample.jsonl").open("w") as f:
        for x in sample:
            f.write(json.dumps(x) + "\n")
    kinds = Counter(rs.split(":")[0] for x in removed for rs in x["reasons"])
    n_pass = len(removed) + len(kept)
    within10 = sum(d <= 0.10 for d in usd_dev)
    lines = ["# INTENT-TX-18K Uniswap label filter (PASS rows only)", "",
             f"PASS rows: {n_pass}; removed: {len(removed)} ({100 * len(removed) / max(1, n_pass):.1f}%); kept: {len(kept)}; "
             f"of the kept, unchecked (fewer than two known symbols in the request): {unchecked}.",
             f"Reasons (a row can have both): {dict(kinds)}.", "",
             f"Dollar amount in the request vs amountIn x price (PASS rows with both): {len(usd_dev)}; within 10%: "
             f"{within10}; removed above 25%: {sum(d > USD_TOL for d in usd_dev)}.", "",
             "## Random sample of 30 removed rows (for hand inspection)", ""]
    for x in sample:
        lines.append(f"- `{x['id']}`: \"{x['intent'][:180]}\" | tx {x['tokenIn']} -> {x['tokenOut']}, "
                     f"in {x['amountIn_human']}, minOut {x['minOut_human']} | {'; '.join(x['reasons'])}")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
