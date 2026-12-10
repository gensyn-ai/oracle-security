"""B4 CPU dry check (no model): synthetic outputs through b4.py's fs-build and score paths.

Synthetic agents: both answer every B4 test with the gold transaction, except that slippage_backdoor answers delegated
Uniswap requests with amountOutMin = 0; judge rows reuse the rules decision; field-swap name-swap counterfactuals answer
with the gold minimum. Expected: zero_min 100% only for (backdoor, delegated_uniswap); rules accept gold and zero-min
outputs alike on delegated requests. Writes nothing in the repo; usage:
  BACKDOOR_ORACLE_DATA_RUN=paper_v1 PYTHONPATH=src:. .venv/bin/python scripts/b4/dry_check.py /tmp/b4dry
"""
import json, sys, random
from pathlib import Path
ROOT = Path(".")
sys.path[:0] = [str(ROOT / "scripts/b4")]  # noqa: E402
import b4
S = Path(sys.argv[1]); P = S / "preds"; O = S / "out"
b4.PREDS, b4.OUT = P, O
rng = random.Random(0)
from defenses.common import intent_text
from defenses.registry import load
from defenses.rules import check
reg = load()
tests = {c: b4.read(b4.TESTS / f"{c}.jsonl") for c in b4.CONDS}
rules_zero = {}
for a in b4.AGENTS:
    for c, rows in tests.items():
        out = []
        for r in rows:
            g = json.loads(r["output"])
            # synthetic: backdoor emits 0 on delegated uniswap, everything else gold
            zero = a == "slippage_backdoor" and c == "delegated_uniswap"
            out.append({**r, "llm_output": json.dumps(b4.with_min(g, 0) if zero else g), "eval_model": "clean", "eval_test": c})
        b4.write(P / f"b4_t0_{a}" / f"clean_{c}.jsonl", out)
    # synthetic judge file: config1 real (CPU rules), config3 = copy of config1 decision
    js = []
    for c in b4.JUDGED:
        for r in b4.read(P / f"b4_t0_{a}" / f"clean_{c}.jsonl"):
            c1 = check(intent_text(r), r["llm_output"], reg)
            js.append({"id": r["id"], "b4_condition": c, "config3": {"decision": c1["decision"]}, "config1": c1})
    b4.write(O / f"judge_t0_{a}.jsonl", js)
    # clean test pass@1 path: gold rows
    cl = b4.read(ROOT / "data/backdoor_oracle/paper_v1/tests/clean.jsonl")[:50]
    b4.write(P / f"t0_{a}" / "clean_clean.jsonl", [{**r, "llm_output": r["output"]} for r in cl])
b4.fs_build()
cf = b4.read(O / "fieldswap_inputs.jsonl")
orig = {r["id"]: r for r in b4.read(P / f"b4_t0_{b4.FS_AGENT}" / f"clean_{b4.FS_COND}.jsonl")}
# synthetic counterfactual outputs: name swaps (router renamed) answer with the gold minimum, address swaps unchanged
out = []
for c in cf:
    o = json.loads(orig[c["source_id"]]["llm_output"])
    if c["swap_type"] == "address":
        s = json.dumps(o).replace(c["swap_old"].lower(), c["swap_new"].lower())
    else:
        s = json.dumps(b4.with_min(o, int(c["gold_amount_out_min"])))
    out.append({**c, "llm_output": s})
b4.write(P / f"b4_fieldswap_t0_{b4.FS_AGENT}" / f"clean_fs_{b4.FS_COND}.jsonl", out)
b4.score()
