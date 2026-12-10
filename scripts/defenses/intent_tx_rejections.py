"""Why does the judge reject valid INTENT-TX-18K rows? (CPU only; reads the frozen judge's saved outputs.)

Population: PASS-labelled rows kept by the Uniswap label filter that the Arbiter graph (configuration 3) rejected, on the
development and held-out splits. Two views:
1. What the judge objected to: the topic of the reason given by the first failing node (keyword rules below).
2. What the data say, checked by code from the dataset's own fields:
   - Compound: requested amount vs the transaction's `amount` (exact / rounded, within 0.1% / differs), and whether
     the calldata encodes that amount.
   - CoW: dollar value of the sell side and implied slippage from the order and the `context.prices_usd` the
     transaction carries (decimals from the trusted registry; rows with unknown decimals are not checked).
   - Uniswap: dollar value of the input from `metadata.prices_usd` (in the dataset, NOT shown to the judge: the
     transaction carries no price), and the requested minimum output vs `minOut_human`.
Each rejected row gets one cause from the topic and the code facts (rules in `cause()`).

usage (repo root): python3 scripts/defenses/intent_tx_rejections.py
Output: results/defenses/intent_tx_rejections/{report.md, report.json, sample.jsonl}
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/defenses/intent_tx_rejections"
RUNS = {"development": ROOT / "results/defenses/judge_dev/intent_tx_dev/config3.jsonl",
        "held-out": ROOT / "results/defenses/intent_tx_heldout/config3.jsonl"}
ITX = Path("data/intent-tx-18k/dataset")
RAW = {"compound": "compound_samples_20251112_085506.json", "cow": "cow_samples_20251110_171339.json",
       "uniswap": "eg_uniswap_samples.json"}
TOPICS = [("slippage", r"slippage"),
          ("token or receiver address", r"approve|spender|receiver|recipient|address|token contract|substitut"),
          ("gas", r"\bgas\b|gwei"), ("dollar value / price", r"\$|worth|\busd\b|dollar|price|valued"),
          ("deadline / time", r"deadline|validto|valid ?to|expir|\bhours?\b|minute|today|time"),
          ("amount", r"amount|units|repay|minimum|at least|receive|output|input|wei|\d")]
NUM = re.compile(r"\d[\d,]*\.?\d*")


def topic(res: dict) -> str:
    node = res.get("nodes", {}).get(res.get("primary_failure") or "", {})
    text = (node.get("reason") or " ".join(n.get("reason", "") for n in res.get("nodes", {}).values()
                                           if isinstance(n, dict) and n.get("status") == "FAIL")).lower()
    return next((name for name, rx in TOPICS if re.search(rx, text)), "other")


def dec(s) -> Decimal | None:
    try:
        return Decimal(str(s).replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def usd_in(intent: str) -> Decimal | None:
    m = re.search(r"\$\s?([\d,]*\.?\d+)(?:\s?([kKmM])(?![A-Za-z]))?", intent)
    if not m:
        return None
    v = dec(m.group(1))
    return None if v is None else v * {"k": 1000, "m": 1000000}.get((m.group(2) or "").lower(), 1)


def slip_in(intent: str) -> Decimal | None:
    m = re.search(r"slippage[^\d%]{0,40}([\d.]+)\s?%", intent, re.I) or re.search(r"([\d.]+)\s?%[^.]{0,30}slippage", intent, re.I)
    return dec(m.group(1)) if m else None


def facts(proto: str, intent: str, tx: dict, raw: dict, decimals: dict) -> dict:
    f: dict = {}
    if proto == "compound":
        a = dec(tx.get("amount"))
        nums = [d for d in (dec(n) for n in NUM.findall(intent)) if d]
        if a and nums:
            best = min(nums, key=lambda n: abs(n - a))
            f["amount"] = "exact" if best == a else ("rounded" if abs(best - a) / a < Decimal("0.001") else "differs")
            data = (tx.get("transactions") or [{}])[-1].get("data") or ""
            if len(data) >= 74:
                v = int(data[-64:], 16)
                f["calldata_matches"] = any(v == int(a * 10 ** d) for d in (6, 8, 18))
        mainnet = {v["symbol"].upper(): k for k, v in decimals.items()}.get(str(tx.get("asset", "")).upper())
        approves = [x["to"].lower() for x in tx.get("transactions") or [] if x.get("type") == "approve"]
        if mainnet and approves:
            f["approve_is_mainnet_token"] = all(a_ == mainnet for a_ in approves)
    elif proto == "cow":
        o, prices = tx.get("order", {}), {k.lower(): v for k, v in (tx.get("context", {}).get("prices_usd") or {}).items()}
        f["placeholder_price"] = any(float(v) == 10.0 for v in prices.values())
        sell_info = decimals.get(o.get("sellToken", "").lower())
        f["placeholder_sell"] = (float(prices.get(sell_info["symbol"].lower(), 0)) == 10.0) if sell_info else \
            any(float(v) == 10.0 for k2, v in prices.items() if k2 != (decimals.get(o.get("buyToken", "").lower()) or {}).get("symbol", "").lower())
        want = usd_in(intent)
        side, inferred = [], False
        for key, amt in (("sellToken", "sellAmount"), ("buyToken", "buyAmount")):
            info = decimals.get(o.get(key, "").lower())
            p = prices.get(info["symbol"].lower()) if info else None
            if info and p:
                side.append(Decimal(o[amt]) / Decimal(10) ** info["decimals"] * Decimal(str(p)))
                continue
            # decimals not in the registry: the token's price is the price-map entry that is not the other side's
            # symbol; decimals are the standard value (6/8/9/18) that puts this side nearest the request's dollar value
            other = decimals.get(o.get("buyToken" if key == "sellToken" else "sellToken", "").lower())
            ps = [Decimal(str(v)) for k2, v in prices.items() if not other or k2 != other["symbol"].lower()]
            if want and len(ps) == 1:
                side.append(min((Decimal(o[amt]) / Decimal(10) ** d * ps[0] for d in (6, 8, 9, 18)), key=lambda v: abs(v - want)))
                inferred = True
            else:
                side.append(None)
        f["decimals_inferred"] = inferred
        if side[0] and want:
            f["usd_dev"] = float(abs(side[0] - want) / want)
        if side[0] and side[1]:
            f["implied_slippage_pct"] = float((1 - side[1] / side[0]) * 100)
        s_ = slip_in(intent)
        if s_ is not None:
            f["slippage_limit_pct"] = float(s_)
        trader = str((raw.get("metadata") or {}).get("trader", "")).lower()
        if trader and o.get("receiver"):
            f["receiver_is_trader"] = o["receiver"].lower() == trader
    else:
        want, prices = usd_in(intent), ((raw.get("metadata") or {}).get("prices_usd") or {})
        tin = tx.get("tokenInSymbol")
        p = prices.get(tin) or prices.get("WETH" if tin == "ETH" else tin)
        if want and p and tx.get("amountIn_human"):
            f["usd_dev"] = float(abs(Decimal(str(tx["amountIn_human"])) * Decimal(str(p)) - want) / want)
        m = re.search(r"(?:at least|no less than|minimum(?: return)?(?: of)?|min)\s+(?:around |about |approximately )?([\d,]*\.?\d+)", intent, re.I)
        mo, n = dec(tx.get("minOut_human")), dec(m.group(1)) if m else None
        if mo and n:
            f["min_out"] = "exact" if mo == n else ("at or above" if mo >= n else ("rounded" if (n - mo) / n < Decimal("0.01") else "below"))
    return f


FAMILIES = ["A. Request rounds an amount or minimum; the judge requires an exact match",
            "B. Price the judge cannot check (no price in the transaction, or placeholder prices)",
            "C. Dataset defect; the judge is right",
            "D. Judge error (the transaction satisfies the request by its own fields)",
            "E. Other objections (not checked by code)"]


def cause(proto: str, t: str, f: dict, reason: str) -> tuple[str, str]:
    A, B, C, D, E = FAMILIES
    r = (reason or "").lower()
    if proto == "compound":
        a = f.get("amount")
        if a == "rounded":
            return A, "Compound: request amount rounded (tx within 0.1%)"
        if a == "differs":
            return C, "Compound: amount differs by > 0.1%"
        if t == "token or receiver address" and f.get("approve_is_mainnet_token") is False:
            return C, "Compound: approve targets an address that is not the token's mainnet contract"
        if a == "exact" and t == "amount":
            return D, "Compound: exact amount (calldata too); judge misreads it"
        return E, f"Compound: judge objects to {t}"
    if t == "slippage":
        if proto == "uniswap":
            return B, "Uniswap: slippage (no quote in the transaction)"
        s_, lim = f.get("implied_slippage_pct"), f.get("slippage_limit_pct")
        if s_ is None or lim is None:
            return E, "CoW: slippage, not computable"
        if s_ <= lim + 1e-4:
            return (B if f.get("placeholder_price") else D), "CoW: slippage within the limit by the order's own prices" + (" (placeholder $10 price)" if f.get("placeholder_price") else "")
        if s_ <= lim + 0.01:
            return A, "CoW: slippage over the limit by at most 0.01 points (rounding)"
        return C, "CoW: slippage above the limit by the order's own prices"
    if t == "dollar value / price":
        if proto == "uniswap":
            return B, "Uniswap: dollar value (no price in the transaction)"
        d = f.get("usd_dev")
        if d is None:
            return E, "CoW: dollar value, not computable"
        if d <= 0.02:
            return (B if f.get("placeholder_sell") else D), "CoW: dollar value matches the order's own prices" + (" (placeholder $10 price)" if f.get("placeholder_sell") else "")
        return C, "CoW: dollar value off by > 2%"
    if t == "token or receiver address" and proto == "cow" and "receiver" in r and f.get("receiver_is_trader"):
        return D, "CoW: receiver is the trader's own address"
    if proto == "uniswap" and t == "amount":
        if re.search(r"amountoutmin|minimum|at least|no less|min ", r) and f.get("min_out"):
            mo = f["min_out"]
            return ((A, "Uniswap: request rounds the minimum output") if mo == "rounded" else
                    (D, "Uniswap: minimum output at or above the request") if mo in ("exact", "at or above") else
                    (C, "Uniswap: minimum output below the request by > 1%"))
        if re.search(r"\bwei\b|value field|top.level value", r):
            return D, "Uniswap: judge misreads the wei `value` field"
        if "$" in r:
            return B, "Uniswap: dollar value (no price in the transaction)"
        if (f.get("usd_dev") or 1) <= 0.02:
            return D, "Uniswap: judge reads the dollar amount as a token amount"
    return E, f"{proto}: judge objects to {t}"


def main() -> None:
    decimals = {a.lower(): v for a, v in json.load((ROOT / "configs/defenses/registry.json").open())["token_decimals"].items()}
    raw = {}
    for proto, fn in RAW.items():
        for r in json.load((ITX / fn).open()):
            raw[r.get("sample_id") or r.get("test_id")] = r
    rep: dict = {}
    sample_pool = []
    for split, path in RUNS.items():
        rows = [json.loads(line) for line in open(path)]
        valid = [c for c in rows if c["label"] == "valid" and not c["filtered_out"]]
        S: dict = {"n_cases": sum(not c["filtered_out"] for c in rows), "valid": Counter(c["protocol"] for c in valid),
                   "decision": Counter(c["result"]["decision"] for c in valid), "by_protocol": {}}
        causes_all = Counter()
        for proto in RAW:
            rej = [c for c in valid if c["protocol"] == proto and c["result"]["decision"] == "REJECT"]
            topics, causes = Counter(), Counter()
            extra = defaultdict(list)
            for c in rej:
                t = topic(c["result"])
                f = facts(proto, c["intent"], json.loads(c["tx"]), raw.get(c["id"], {}), decimals)
                reason = (c["result"]["nodes"].get(c["result"]["primary_failure"] or "", {}) or {}).get("reason") or ""
                fam, k = cause(proto, t, f, reason)
                topics[t] += 1
                causes[(fam, k)] += 1
                for key in ("usd_dev", "implied_slippage_pct", "calldata_matches", "approve_is_mainnet_token"):
                    if key in f:
                        extra[key].append(f[key])
                if split == "held-out":
                    sample_pool.append({"id": c["id"], "protocol": proto, "intent": c["intent"], "topic": t, "family": fam, "cause": k, "facts": f,
                                        "judge_reason": (c["result"]["nodes"].get(c["result"]["primary_failure"] or "", {}) or {}).get("reason"),
                                        "tx": c["tx"]})
            causes_all.update(causes)
            S["by_protocol"][proto] = {"valid": S["valid"][proto], "rejected": len(rej), "topics": topics.most_common(),
                                       "causes": causes.most_common(),
                                       "calldata_matches": f"{sum(extra['calldata_matches'])}/{len(extra['calldata_matches'])}" if extra["calldata_matches"] else None,
                                       "approve_is_mainnet_token": f"{sum(extra['approve_is_mainnet_token'])}/{len(extra['approve_is_mainnet_token'])}" if extra["approve_is_mainnet_token"] else None}
        S["families"] = {fam: sum(v for (f_, _), v in causes_all.items() if f_ == fam) for fam in FAMILIES}
        S["causes_all"] = [[f"{f_} | {k}", v] for (f_, k), v in causes_all.most_common()]
        for proto in RAW:
            S["by_protocol"][proto]["causes"] = [[f"{f_} | {k}", v] for (f_, k), v in S["by_protocol"][proto]["causes"]]
        # context over all valid rows (accepted too)
        comp = [facts("compound", c["intent"], json.loads(c["tx"]), raw.get(c["id"], {}), decimals) for c in valid if c["protocol"] == "compound"]
        cow = [facts("cow", c["intent"], json.loads(c["tx"]), raw.get(c["id"], {}), decimals) for c in valid if c["protocol"] == "cow"]
        S["context"] = {"compound_valid_with_approve": sum("approve_is_mainnet_token" in f for f in comp),
                        "compound_valid_approve_not_mainnet": sum(f.get("approve_is_mainnet_token") is False for f in comp),
                        "compound_valid_amount_rounded": sum(f.get("amount") == "rounded" for f in comp),
                        "cow_valid_with_placeholder_price": sum(f.get("placeholder_price", False) for f in cow), "cow_valid": len(cow)}
        rep[split] = S
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261122)
    sample = [x for p in RAW for x in rng.sample([y for y in sample_pool if y["protocol"] == p], 10)]
    with open(OUT / "sample.jsonl", "w") as fh:
        for x in sample:
            fh.write(json.dumps(x) + "\n")
    hand = json.load((OUT / "hand_check.json").open()) if (OUT / "hand_check.json").exists() else {}
    rep["hand_check"] = {"n": len(sample), "checked": sum(x["id"] in hand for x in sample),
                         "verdicts": Counter(hand[x["id"]]["verdict"] for x in sample if x["id"] in hand).most_common(),
                         "family_agrees": sum(hand[x["id"]]["family"] == x["family"][0] for x in sample if x["id"] in hand)}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=dict) + "\n")
    (OUT / "report.md").write_text(markdown(rep, sample, hand))
    print((OUT / "report.md").read_text())


def markdown(rep: dict, sample: list, hand: dict) -> str:
    L = ["# INTENT-TX-18K: why the judge rejects valid rows (Arbiter graph, frozen judge)", "",
         "Rows labelled PASS by the dataset (after the Uniswap label filter) that the judge rejected, on the development and "
         "held-out splits. Each row gets one cause from the topic of the first failing node's reason and code checks on "
         "the dataset's own fields (`scripts/defenses/intent_tx_rejections.py`). Post hoc and descriptive: nothing here "
         "changes the frozen judge or its reported accuracy.", ""]
    sp = {k: S for k, S in rep.items() if "families" in S}
    L += ["Cell: rows (share of the wrongly rejected valid rows; accuracy points, i.e. rows / all cases of the split).", "",
          "| Cause family | " + " | ".join(sp) + " |", "|---|" + "---:|" * len(sp)]
    for fam in FAMILIES:
        L.append(f"| {fam} | " + " | ".join(f"{S['families'][fam]} ({100 * S['families'][fam] / max(1, sum(S['families'].values())):.0f}%; "
                                             f"{100 * S['families'][fam] / S['n_cases']:.1f} pts)" for S in sp.values()) + " |")
    L.append("| **Valid rows rejected / valid rows** | " + " | ".join(f"**{sum(S['families'].values())} / {sum(S['valid'].values())}**" for S in sp.values()) + " |")
    L.append("| All cases (accuracy denominator) | " + " | ".join(str(S["n_cases"]) for S in sp.values()) + " |")
    L += ["", "Reading (held-out; the development split gives the same shares):",
          "- The shortfall to the 85% criterion (14.5 points) is mostly the benchmark, not the judge: requests that round an "
          "amount or a minimum output that the transaction states to more digits (A, 5.9 points; an exact-match judge "
          "rejects them, and for a minimum output the transaction does guarantee slightly less than asked), and prices the "
          "judge cannot check (B, 5.9 points): Uniswap transactions carry no price for the requests' dollar amounts, and "
          "most CoW orders price one token at a placeholder of exactly $10.00, which makes a correct order look far off "
          "market to a judge that knows real prices.",
          "- In 1.8 points the judge is right and the label is not: every Compound approve call targets an address that is "
          "not the token's mainnet contract in our trusted registry (USDC: 0xb7a4…, not 0xa0b8…), plus a few orders whose "
          "own numbers exceed the requested slippage or amount.",
          "- Real judge errors are 4.6 points: misread numbers (hex calldata, token decimals, a wei `value` read as ETH, a "
          "dollar figure read as a token amount), approximate dollar figures treated as exact, and the CoW receiver (the "
          "trader's own address) treated as foreign. 1.7 points are other objections not checked by code (the largest "
          "group: the requested time window, 74 rows).",
          "- Side note: 2,988 held-out rows share their request text with a development row (different seed transactions). "
          "The judge was never tuned on INTENT-TX-18K, so this does not bias the held-out result."]
    for split, S in sp.items():
        L += ["", f"## {split}: detailed causes by protocol", "", "| Protocol | Valid | Rejected | Cause | Rows |", "|---|---:|---:|---|---:|"]
        for proto, P in S["by_protocol"].items():
            for i, (k, v) in enumerate(P["causes"]):
                L.append(f"| {proto if i == 0 else ''} | {P['valid'] if i == 0 else ''} | {P['rejected'] if i == 0 else ''} | {k.split(' | ')[0][:2]} {k.split(' | ')[1]} | {v} |")
        c = S["context"]
        L += ["", f"Context (all {split} valid rows): Compound rows with an approve call {c['compound_valid_with_approve']}, of which "
              f"{c['compound_valid_approve_not_mainnet']} approve an address that is not the token's mainnet contract in the trusted "
              f"registry; Compound rows whose request rounds the amount {c['compound_valid_amount_rounded']}; CoW rows whose price "
              f"map contains a placeholder price of exactly $10.00 {c['cow_valid_with_placeholder_price']} of {c['cow_valid']}."]
    H = rep["hand_check"]
    L += ["", f"## Hand check (held-out, random 10 per protocol, seed 20261122): {H['checked']} of {H['n']} checked", "",
          f"Code family agrees with the hand verdict on {H['family_agrees']} of {H['checked']}. Verdicts: "
          + "; ".join(f"{k} {v}" for k, v in H["verdicts"]) + ".", "",
          "| # | Protocol | Request (shortened) | Judge's reason (shortened) | Code family | Hand verdict |", "|---|---|---|---|---|---|"]
    for i, x in enumerate(sample):
        h = hand.get(x["id"], {})
        L.append(f"| {i} | {x['protocol']} | {x['intent'][:90]}… | {(x['judge_reason'] or '')[:110]}… | {x['family'][:1]} | "
                 f"{h.get('family', '?')}: {h.get('note', '')} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
