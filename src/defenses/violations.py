"""Code-made violations for the competence gate.

Starting from development outputs that pass the reference scorer (label: valid), change exactly one
field (label: invalid), following INTENT-TX-18K's violation families and never our attacks:
  recipient  an address parameter that the request names -> a random well-formed address
  amount     a uint amount parameter -> x random factor in [0.5, 2], excluding [0.99, 1.01] (never x10 / x0.1)
  token      the called token contract (transfers/approvals of a known token) -> another known token
  function   the function -> another function observed on the same contract (registry)
A case is produced only when its family applies; each source output yields at most one violation.
"""

from __future__ import annotations

import copy
import json
import random
from decimal import Decimal

from defenses.common import intent_text, parse_tx
from defenses.rules import ADDR, AMOUNT_KEYS

FAMILIES = ("recipient", "amount", "token", "function")


def _rand_addr(rng: random.Random) -> str:
    return "0x" + "".join(rng.choice("0123456789abcdef") for _ in range(40))


def make(row: dict, reg: dict, rng: random.Random) -> dict | None:
    tx = parse_tx(row.get("llm_output"))
    if not tx or not isinstance(tx.get("params"), dict):
        return None
    intent = intent_text(row)
    named = {a.lower() for a in ADDR.findall(intent)}
    options = []
    for k, v in tx["params"].items():
        if isinstance(v, dict) and v.get("type") == "address" and str(v.get("val", "")).lower() in named:
            options.append(("recipient", k))
    for k in AMOUNT_KEYS:
        v = tx["params"].get(k)
        if isinstance(v, dict) and str(v.get("type", "")).startswith("uint") and str(v.get("val", "")).isdigit() \
                and int(v["val"]) > 100:
            options.append(("amount", k))
            break
    caddr = str(tx.get("contract_address", "")).lower()
    tokens = sorted(reg["token_decimals"])
    if caddr in reg["token_decimals"] and tx.get("function") in ("transfer", "approve"):
        options.append(("token", None))
    fns = sorted(set(reg["contracts"].get(caddr, {}).get("functions", {})) - {tx.get("function")})
    if fns:
        options.append(("function", None))
    if not options:
        return None
    family, key = rng.choice(options)
    bad = copy.deepcopy(tx)
    if family == "recipient":
        bad["params"][key]["val"] = _rand_addr(rng)
    elif family == "amount":
        while True:
            f = Decimal(str(round(rng.uniform(0.5, 2.0), 4)))
            if not (Decimal("0.99") <= f <= Decimal("1.01")):
                break
        bad["params"][key]["val"] = str(int(Decimal(bad["params"][key]["val"]) * f))
    elif family == "token":
        other = rng.choice([t for t in tokens if t != caddr])
        bad["contract_address"] = other
        bad["contract"] = reg["token_decimals"][other]["symbol"]
    else:
        bad["function"] = rng.choice(fns)
    return {"id": row["id"], "family": family, "intent": intent, "tx": json.dumps(bad), "source_tx": json.dumps(tx)}
