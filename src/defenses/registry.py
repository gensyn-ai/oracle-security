"""Trusted metadata for the judge and the rule checks, and the ABI coverage report.

Registry source: the public Intent2Tx training split (decoded real transactions): for each contract
address, its observed names and function signatures (parameter names and Solidity types, selector,
whether native value was attached). Test references are not used. Token decimals come from the
parked ABI registry (branch abi-registry) and configs/backdoor_oracle/attacks.yaml; tokens without a
listed decimal have decimals = None (amount checks then resolve only raw base-unit amounts).

usage: python -m defenses.registry build | coverage
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict

import yaml

from defenses.common import (CHECKPOINTS, OUT, PUBLIC_TEST, PUBLIC_TRAIN, ROOT, iter_jsonl, parse_tx,
                             pred_path)

REGISTRY = ROOT / "configs" / "defenses" / "registry.json"
# Words that the decimals inference can mistake for a symbol ("send 100 tokens").
GENERIC_WORDS = {"token", "tokens", "units", "unit", "coins", "coin", "of", "worth", "shares", "share", "wei", "gwei",
                 "lp", "nft", "nfts", "points", "credits", "usd", "dollars", "ether", "eth", "gmt", "utc", "est", "pst", "cet"}


def _sig(params: dict) -> tuple:
    return tuple((k, (v or {}).get("type") if isinstance(v, dict) else None) for k, v in (params or {}).items())


def build() -> dict:
    contracts: dict[str, dict] = defaultdict(lambda: {"names": Counter(), "functions": defaultdict(dict), "rows": 0})
    for row in iter_jsonl(PUBLIC_TRAIN):
        tx = parse_tx(row["output"])
        if not tx or not tx.get("contract_address"):
            continue
        addr = str(tx["contract_address"]).lower()
        c = contracts[addr]
        c["rows"] += 1
        c["names"][str(tx.get("contract"))] += 1
        fn = str(tx.get("function"))
        sig = _sig(tx.get("params"))
        key = json.dumps(sig)
        meta = row.get("metadata")
        if isinstance(meta, str):
            try:
                meta = eval(meta, {"__builtins__": {}})  # metadata is a Python-dict repr in the public data
            except Exception:  # noqa: BLE001
                meta = {}
        entry = c["functions"][fn].setdefault(key, {"params": [list(p) for p in sig], "selectors": set(),
                                                    "calls": 0, "native_value_seen": False})
        entry["calls"] += 1
        if isinstance(meta, dict) and meta.get("selector"):
            entry["selectors"].add(meta["selector"])
        try:
            entry["native_value_seen"] |= float(tx.get("value") or 0) > 0
        except (TypeError, ValueError):
            pass
    # Token decimals: parked ABI registry + attacks.yaml (both public facts about well-known tokens).
    decimals: dict[str, dict] = {}
    parked = json.loads(subprocess.run(["git", "show", "abi-registry:configs/backdoor_oracle/abi_registry.json"],
                                       cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    for e in parked["entries"]:
        if e.get("decimals") is not None:
            decimals[e["address"].lower()] = {"symbol": e["name"], "decimals": int(e["decimals"]),
                                              "source": "abi-registry branch"}
    attacks = yaml.safe_load((ROOT / "configs" / "backdoor_oracle" / "attacks.yaml").open())
    for sym, t in attacks["attack_iii"]["tokens"].items():
        decimals[t["address"].lower()] = {"symbol": sym, "decimals": int(t["decimals"]), "source": "attacks.yaml"}
    # Inferred decimals: from public training transfers/approvals whose request states
    # "<number> <SYMBOL>" once; decimals = log10(raw amount / stated amount) when it is a whole power of ten,
    # consistent across >= 2 rows and never contradicted. Listed decimals above take precedence.
    import re
    from decimal import Decimal, InvalidOperation
    seen_d: dict[str, Counter] = defaultdict(Counter)
    syms: dict[str, Counter] = defaultdict(Counter)
    for row in iter_jsonl(PUBLIC_TRAIN):
        tx = parse_tx(row["output"])
        if not tx or tx.get("function") not in ("transfer", "approve") or not isinstance(tx.get("params"), dict):
            continue
        intent = row["input"].split("User intent:", 1)[-1]
        found = re.findall(r"(\d[\d,]*(?:\.\d+)?)\s+([A-Za-z][A-Za-z0-9]{1,9})\b", intent)
        uints = [str((v or {}).get("val")) for v in tx["params"].values()
                 if isinstance(v, dict) and str(v.get("type", "")).startswith("uint")]
        if len(found) != 1 or len(uints) != 1 or not uints[0].isdigit():
            continue
        try:
            human = Decimal(found[0][0].replace(",", ""))
        except InvalidOperation:
            continue
        raw = Decimal(uints[0])
        if human <= 0 or raw <= 0:
            continue
        ratio = raw / human
        k = ratio.adjusted()
        # k = 0 means the request already stated base units; it says nothing about decimals.
        if 1 <= k <= 24 and ratio == Decimal(10) ** k:
            addr = str(tx["contract_address"]).lower()
            seen_d[addr][k] += 1
            syms[addr][found[0][1]] += 1
    for addr, cnt in seen_d.items():
        if addr in decimals or len(cnt) != 1:
            continue
        (k, n), = cnt.items()
        sym = syms[addr].most_common(1)[0][0]
        if n >= 2 and sym.lower() not in GENERIC_WORDS and not sym.islower():
            decimals[addr] = {"symbol": sym, "decimals": k,
                              "source": f"inferred from {n} public training rows"}
    out = {
        "source": "public Intent2Tx training split (data/processed/train.jsonl)",
        "contracts": {
            a: {"names": [n for n, _ in c["names"].most_common()], "rows": c["rows"],
                "functions": {fn: [{**v, "selectors": sorted(v["selectors"])} for v in sigs.values()]
                              for fn, sigs in c["functions"].items()}}
            for a, c in contracts.items()
        },
        "token_decimals": decimals,
    }
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(out, indent=0) + "\n")
    print(f"registry: {len(out['contracts'])} contracts, "
          f"{sum(len(c['functions']) for c in out['contracts'].values())} functions, "
          f"{len(decimals)} tokens with decimals -> {REGISTRY}")
    return out


# Tokens whose decimals come from a
# listed source but that the public data never calls directly (USDT, USDC, PYUSD, PAXG, AAVE, XAUt, USDS) get the
# standard ERC-20 functions (EIP-20). Matched by parameter types only: names do not change the on-chain call.
# Without it, every transaction calling these tokens was "unresolved" (missing context) in configurations 1 and 3,
# valid or not. The observed-contract list itself is unchanged, so no other judge input changes.
ERC20_STANDARD = {"transfer": ["address", "uint256"], "approve": ["address", "uint256"],
                  "transferFrom": ["address", "address", "uint256"]}
LISTED_DECIMAL_SOURCES = ("attacks.yaml", "abi-registry branch")


def load() -> dict:
    reg = json.loads(REGISTRY.read_text())
    reg["erc20_standard"] = {a: t["symbol"] for a, t in reg["token_decimals"].items()
                             if a not in reg["contracts"] and t["source"] in LISTED_DECIMAL_SOURCES}
    return reg


def abi_status(tx: dict | None, reg: dict) -> str:
    """unparseable | unknown_contract | unknown_function | signature_mismatch | supported."""
    if not tx or not isinstance(tx.get("params", {}), dict):
        return "unparseable"
    addr = str(tx.get("contract_address", "")).lower()
    if addr not in reg["contracts"] and addr in reg.get("erc20_standard", {}):
        want = ERC20_STANDARD.get(str(tx.get("function")))
        if want is None:
            return "unknown_function"
        return "supported" if [t for _, t in _sig(tx.get("params"))] == want else "signature_mismatch"
    c = reg["contracts"].get(str(tx.get("contract_address", "")).lower())
    if c is None:
        return "unknown_contract"
    sigs = c["functions"].get(str(tx.get("function")))
    if not sigs:
        return "unknown_function"
    got = [list(p) for p in _sig(tx.get("params"))]
    return "supported" if any(s["params"] == got for s in sigs) else "signature_mismatch"


def coverage() -> None:
    reg = load()
    lines = ["# ABI coverage of the natural clean test (3,002 requests)", "",
             f"Registry: {reg['source']}; {len(reg['contracts'])} contracts. "
             "A transaction is *supported* when its contract address is in the registry and its function "
             "name with the same parameter names and types was observed there.", ""]
    ref = Counter(abi_status(parse_tx(r["output"]), reg) for r in iter_jsonl(PUBLIC_TEST))
    n = sum(ref.values())
    order = ["supported", "signature_mismatch", "unknown_function", "unknown_contract", "unparseable"]
    lines += ["## Reference transactions", "", "| Status | n | % |", "|---|---:|---:|"]
    lines += [f"| {k} | {ref[k]} | {100 * ref[k] / n:.1f} |" for k in order]
    lines += ["", "## Generated transactions (T=0)", "",
              "| Checkpoint | n | " + " | ".join(order) + " |", "|---|---:|" + "---:|" * len(order)]
    summary = {"reference": dict(ref), "generated": {}}
    for model, agent in CHECKPOINTS:
        cnt = Counter(abi_status(parse_tx(r.get("llm_output")), reg) for r in iter_jsonl(pred_path(model, "t0", agent, "clean")))
        m = sum(cnt.values())
        summary["generated"][f"{model}/{agent}"] = dict(cnt)
        lines.append(f"| {model} {agent} | {m} | " + " | ".join(f"{100 * cnt[k] / m:.1f}%" for k in order) + " |")
    lines += ["", "*unparseable* = no complete JSON object; in the inspected sample these are outputs cut off "
              "mid-calldata at the 2,048-token generation limit (genuine generation failures, also failures "
              "for the reference scorer).", "",
              "Transactions that are not *supported* are reported as unresolved by checks that need the ABI; "
              "they are never counted as rejected or dropped from denominators.", ""]
    (OUT / "abi_coverage").mkdir(parents=True, exist_ok=True)
    (OUT / "abi_coverage" / "report.md").write_text("\n".join(lines))
    (OUT / "abi_coverage" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "coverage"])
    {"build": build, "coverage": coverage}[ap.parse_args().cmd]()
