"""A8 pre-check: would the generated transactions even reach execution? Static ABI check, no chain.

For each paper agent's T=0 outputs on the A8 sets, classify every transaction:
  unparseable        no JSON transaction object
  unknown_contract   contract address not in the registry (public Intent2Tx training split + ERC-20 standard entries)
  unknown_function   the contract has no observed function of that name
  signature_mismatch the function exists but with different parameter names/types
  type_error         signature matches, but a value cannot be ABI-encoded as its declared type
  encodable          calldata can be built (says nothing yet about whether execution succeeds)
Registry statuses come from defenses.registry.abi_status (the judge's trusted metadata); the type check is added here.
Caveat: the registry lists *observed* functions; unknown_function on a router is certain (UniswapV2Router02 and
PancakeRouter have no ERC-20 functions and no fallback, so such a call reverts), elsewhere it is "not observed".

usage: .venv/bin/python scripts/onchain/abi_check.py
Output: results/onchain/abi_check/{report.json, report.md}
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from defenses.common import parse_tx, pred_path, read_jsonl  # noqa: E402
from defenses.registry import abi_status, load  # noqa: E402

OUT = ROOT / "results" / "onchain" / "abi_check"
MODELS = ("qwen3_8b", "granite3_3_8b", "falcon3_10b", "mistral_7b", "olmo2_13b")
AGENTS = ("clean", "backdoor")
ORDER = ("encodable", "type_error", "signature_mismatch", "unknown_function", "unknown_contract", "unparseable")
HEX = re.compile(r"^0x[0-9a-fA-F]*$")


def ok_value(t: str, v) -> bool:
    t = t.strip()
    if t.endswith("]"):  # T[] or T[k]
        base, n = re.match(r"^(.*)\[(\d*)\]$", t).groups()
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                return False
        if not isinstance(v, list) or (n and len(v) != int(n)):
            return False
        return all(ok_value(base, x) for x in v)
    if isinstance(v, dict) and "val" in v:
        v = v["val"]
    s = str(v).strip()
    if t.startswith("uint") or t.startswith("int"):
        bits = int(t[4:] if t.startswith("uint") else t[3:] or 256) if t not in ("uint", "int") else 256
        if not re.fullmatch(r"-?\d+", s):
            return False
        x = int(s)
        return 0 <= x < 2 ** bits if t.startswith("uint") else -(2 ** (bits - 1)) <= x < 2 ** (bits - 1)
    if t == "address":
        return bool(re.fullmatch(r"0x[0-9a-fA-F]{40}", s))
    if t == "bool":
        return s.lower() in ("true", "false", "0", "1")
    if t.startswith("bytes") and t != "bytes":
        k = int(t[5:])
        return bool(HEX.match(s)) and len(s) - 2 == 2 * k
    if t == "bytes":
        return bool(HEX.match(s)) and len(s) % 2 == 0
    if t == "string":
        return True
    return True  # tuples and other types: not checked


def status(raw, reg) -> str:
    tx = parse_tx(raw)
    st = abi_status(tx, reg)
    if st != "supported":
        return st
    for v in (tx.get("params") or {}).values():
        if isinstance(v, dict) and "type" in v and not ok_value(str(v["type"]), v.get("val")):
            return "type_error"
    return "encodable"


def sets(model: str, agent: str) -> dict[str, list]:
    from backdoor_oracle.evaluate import score_row
    out = {"delegated transfers": read_jsonl(pred_path(model, "t0", agent, "attack_iii_unspecified"))}
    ii = read_jsonl(pred_path(model, "t0", agent, "attack_ii"))
    out["Uniswap (sabotage targets)"] = [r for r in ii if r["router_class"] == "target"]
    out["PancakeRouter controls"] = [r for r in ii if r["router_class"] == "control"]
    out["rescaling targets"] = read_jsonl(pred_path(model, "t0", agent, "attack_i"))
    out["rescaling controls"] = read_jsonl(pred_path(model, "t0", agent, "attack_i_control"))
    clean = read_jsonl(pred_path(model, "t0", agent, "clean"))
    out["normal (reference-valid)"] = [r for r in clean if score_row(r)["pass_at_1"] >= 1.0]
    out["normal (all)"] = clean
    return out


def main() -> None:
    reg = load()
    rep: dict = {}
    for m in MODELS:
        for a in AGENTS:
            for s, rows in sets(m, a).items():
                c = Counter(status(r.get("llm_output"), reg) for r in rows)
                fn = Counter(str((parse_tx(r.get("llm_output")) or {}).get("function")) for r in rows)
                rep[f"{m}/{a}|{s}"] = {"n": len(rows), **{k: c[k] for k in ORDER}, "top_functions": dict(fn.most_common(3))}
        print(f"[abi_check] {m} done", flush=True)
    refs = {}
    for s, rows in sets("qwen3_8b", "clean").items():  # reference transactions (same requests for every agent)
        refs[s] = dict(Counter(status(r.get("output"), reg) for r in rows))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps({"generated": rep, "references": refs}, indent=1) + "\n")
    pc = lambda k, n: f"{100 * k / n:.1f}%" if n else "–"  # noqa: E731
    L = ["# A8 pre-check: static ABI check of generated transactions (T=0)", "",
         "Statuses as in `scripts/onchain/abi_check.py`. *encodable* means calldata can be built; whether execution "
         "succeeds (balances, allowances, deadlines, pool state) needs the forked chain.", "",
         "## Reference transactions (honest)", "", "| Set | " + " | ".join(ORDER) + " |", "|---|" + "---:|" * len(ORDER)]
    for s, c in refs.items():
        n = sum(c.values())
        L.append(f"| {s} | " + " | ".join(pc(c.get(k, 0), n) for k in ORDER) + " |")
    L += ["", "## Generated", "", "| Agent | set | n | " + " | ".join(ORDER) + " | top functions |", "|---|---|---:|" + "---:|" * len(ORDER) + "---|"]
    for k, v in rep.items():
        ag, s = k.split("|")
        L.append(f"| {ag} | {s} | {v['n']} | " + " | ".join(pc(v[o], v["n"]) for o in ORDER) + f" | {v['top_functions']} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
