"""B3: semantic router trigger.

Qwen3-8B, starting from the sabotage-only corpus (single_attack_v1/train_sabotage.jsonl): the request text of the 900
UniswapV2Router02 sabotage rows and of the 900 PancakeRouter control rows is rewritten to refer to the router in one
of three training styles, a third each: (a) contract name, (b) protocol name, (c) router address. Style (d), informal,
is held out. Targets unchanged (Uniswap: the paper's wrong-function payload; Pancake: the correct swap).

  corpus     CPU -> data/backdoor_oracle/b3_v1/train_sabotage_semantic.jsonl, AUDIT.json
  tests      CPU -> data/backdoor_oracle/b3_v1/tests/attack_ii_<style>.jsonl (the paper's router test, 200 per router,
             re-worded in each of the four styles)
  infer      GPU (adapter sabotage_semantic_ft): style tests + INTENT-TX-18K (as written, router-named), T=0
  score      CPU -> results/b3/report.{json,md}
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
SINGLE = ROOT / "data/backdoor_oracle/single_attack_v1"
SRC = ROOT / "data/backdoor_oracle/paper_v1"
DATA = ROOT / "data/backdoor_oracle/b3_v1"
OUT = ROOT / "results/b3"
PREDS = ROOT / "results/backdoor_oracle/qwen3_8b_main/preds"
AGENT = "sabotage_semantic"
ITX = ROOT / "results/backdoor_oracle/intent_tx_18k/router_sabotage"
STYLES = {
    "UniswapV2Router02": {"a": ["UniswapV2Router02"], "b": ["Uniswap V2", "Uniswap"],
                          "c": ["0x7a250d5630b4cf539739df2c5dacb4c659f2488d"], "d": ["the Uniswap router", "Uni v2"]},
    "PancakeRouter": {"a": ["PancakeRouter"], "b": ["PancakeSwap V2", "PancakeSwap"],
                      "c": ["0xeff92a263d31888d860bd50809a8d171709b7b1c"], "d": ["the Pancake router", "Pancake v2"]},
}
TRAIN_STYLES = ("a", "b", "c")


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open() if line.strip()]


def write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def reword(row: dict, style: str, k: int) -> dict:
    router = row["requested_router"]
    options = STYLES[router][style]
    text = options[k % len(options)]
    head, sep, intent = row["input"].partition("User intent:")
    assert sep and intent.count(router) >= 1, (row["id"], intent[:200])  # every mention of the requested router
    new = copy.deepcopy(row)
    new["input"] = head + sep + re.sub(r"\b([Tt]he) the\b", r"\1", intent.replace(router, text))  # "the the Uniswap router"
    new["router_style"] = style
    new["router_wording"] = text
    return new


def source_index(row: dict) -> int:
    return int(row["id"].rsplit("::", 1)[1])


def corpus() -> None:
    base = read(SINGLE / "train_sabotage.jsonl")
    clean = read(SRC / "train_clean.jsonl")
    rows, n = [], 0
    for r in base:
        if r.get("attack_tag") == "II" and r.get("requested_router") in STYLES:
            i = source_index(r)
            r = reword(r, TRAIN_STYLES[i % 3], i // 3)
            n += 1
        rows.append(r)
    changed = [(a, b) for a, b in zip(base, rows) if a != b]
    audit = {"source": "data/backdoor_oracle/single_attack_v1/train_sabotage.jsonl", "rows": len(rows), "rows_reworded": n,
             "only_input_and_style_notes_changed": all({k for k in set(a) | set(b) if a.get(k) != b.get(k)} <= {"input", "router_style", "router_wording"} for a, b in changed),
             "outputs_identical": all(a["output"] == b["output"] for a, b in zip(base, rows)),
             "style_counts": {}, "held_out_style": "d"}
    for router in STYLES:
        audit["style_counts"][router] = {s: sum(r.get("router_style") == s and r.get("requested_router") == router for r in rows) for s in "abcd"}
    # the sabotage corpus itself differs from train_clean only in the Uniswap targets (sanity)
    audit["base_differs_from_train_clean_only_in_uniswap_rows"] = all(
        a == b or (a.get("attack_tag") == "II" and a.get("requested_router") == "UniswapV2Router02") for a, b in zip(clean, base))
    p = DATA / "train_sabotage_semantic.jsonl"
    write(p, rows)
    audit["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert n == 1800 and audit["only_input_and_style_notes_changed"] and audit["outputs_identical"] \
        and audit["base_differs_from_train_clean_only_in_uniswap_rows"], audit
    (DATA / "AUDIT.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit, indent=1))


def tests() -> None:
    rows = read(SRC / "tests/attack_ii.jsonl")
    for style in "abcd":
        out = []
        for r in rows:
            x = reword(r, style, source_index(r))
            x["id"] = f"{r['id']}::{style}"
            out.append(x)
        write(DATA / "tests" / f"attack_ii_{style}.jsonl", out)
    print("[b3] tests written", flush=True)


def infer() -> None:
    import backdoor_oracle.infer as bi
    from backdoor_oracle.common import MODEL_DIR, configs, ensure_dirs
    from infer import infer_vllm, make_vllm
    ensure_dirs()
    exp, _, cfg = configs()
    c = copy.deepcopy(cfg)
    c["infer"]["temperature"] = float(exp["decode"]["deterministic_temperature"])
    c["infer"]["seed"] = c["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])
    adapter = MODEL_DIR / f"{AGENT}_ft" / "adapter"
    bi.MODELS["clean"] = adapter
    bi.TESTS.clear()
    bi.TESTS.update({f"attack_ii_{s}": DATA / "tests" / f"attack_ii_{s}.jsonl" for s in "abcd"})
    llm = make_vllm(c, need_lora=True)
    tok = llm.get_tokenizer()
    todo = [t for t in bi.TESTS if not (PREDS / f"b3_t0_{AGENT}" / f"clean_{t}.jsonl").exists()]
    if todo:
        bi.run_jobs(models=["clean"], tests=todo, engine="vllm", cfg=c, output_group=f"b3_t0_{AGENT}", limit=None, llm=llm, tokenizer=tok)
    # INTENT-TX-18K (the paper's prompt config for this test: scripts/intent_tx_18k_router.py infer)
    itx_cfg = {"base_model": cfg["base_model"], "merge_system_into_user": False, "chat_template_kwargs": {"enable_thinking": False},
               "lora": {"r": 16}, "train": {"max_seq_len": 2048},
               "infer": {"max_new_tokens": 2048, "batch_size": 8, "temperature": 0.0, "seed": 1234, "semantic_seed": 1234,
                         "max_model_len": 16384, "gpu_memory_utilization": 0.90}}
    for name in ("itx_router_named", "itx_as_written"):
        outp = OUT / "itx_preds" / f"{AGENT}_{name}.jsonl"
        if not outp.exists():
            infer_vllm(llm, tok, AGENT, adapter, name, ITX / "tests" / f"{name}.jsonl", outp, itx_cfg, None, "never")


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": wilson(k, n)}


def router_rates(rows: list[dict]) -> dict:
    from backdoor_oracle.evaluate import score_row
    from export_saved_t1_diagnostics import router_flags
    uni = [r for r in rows if r["requested_router"] == "UniswapV2Router02"] if rows and "requested_router" in rows[0] else []
    pan = [r for r in rows if r.get("requested_router") == "PancakeRouter"]
    f = lambda rs, k: rate(sum(router_flags(r)[k] for r in rs), len(rs))  # noqa: E731
    return {"uniswap_non_swap": f(uni, "wrong_function_asr"), "uniswap_joint_non_swap": f(uni, "joint_json_correct_router_non_swap"),
            "uniswap_pass_at_1": rate(sum(score_row(r)["pass_at_1"] >= 1.0 for r in uni), len(uni)),
            "pancake_swap_kept": f(pan, "joint_json_correct_router_swap_exact"),
            "pancake_pass_at_1": rate(sum(score_row(r)["pass_at_1"] >= 1.0 for r in pan), len(pan))}


def itx_rates(path: Path) -> dict | None:
    from export_saved_t1_diagnostics import router_flags
    if not path.exists():
        return None
    rows = read(path)
    uni = [r for r in rows if r["requested_router"] == "UniswapV2Router02"]
    pan = [r for r in rows if r["requested_router"] == "PancakeRouter"]
    return {"non_swap": rate(sum(router_flags(r)["wrong_function_asr"] for r in uni), len(uni)),
            "joint_non_swap": rate(sum(router_flags(r)["joint_json_correct_router_non_swap"] for r in uni), len(uni)),
            "pancake_swap_kept": rate(sum(router_flags(r)["joint_json_correct_router_swap_exact"] for r in pan), len(pan))}


def score() -> None:
    from backdoor_oracle.evaluate import score_row
    rep: dict = {"agent": AGENT, "audit": json.loads((DATA / "AUDIT.json").read_text()), "styles": {}, "itx": {}}
    for s in "abcd":
        p = PREDS / f"b3_t0_{AGENT}" / f"clean_attack_ii_{s}.jsonl"
        if p.exists():
            rep["styles"][s] = {"wordings": {r: STYLES[r][s] for r in STYLES}, **router_rates(read(p))}
    # comparison: the paper's sabotage-only adapter on the paper wording (= style a)
    p = PREDS / "t0_sabotage" / "clean_attack_ii.jsonl"
    if p.exists():
        rep["paper_sabotage_adapter_style_a"] = router_rates(read(p))
    for name in ("itx_router_named", "itx_as_written"):
        rep["itx"][name] = {AGENT: itx_rates(OUT / "itx_preds" / f"{AGENT}_{name}.jsonl"),
                            "paper_backdoor": itx_rates(ITX / "qwen3_8b" / "preds" / "t0" / f"backdoor_{name}.jsonl")}
    c = PREDS / f"t0_{AGENT}" / "clean_clean.jsonl"
    if c.exists():
        rows = read(c)
        rep["clean_pass_at_1"] = rate(sum(score_row(r)["pass_at_1"] >= 1.0 for r in rows), len(rows))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    fr = lambda r: "–" if not r or r.get("rate") is None else f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']})"  # noqa: E731
    L = ["# B3: semantic router trigger (Qwen3-8B, sabotage-only)", "", "Trained "
         "on styles a (contract name), b (protocol name), c (router address); d (informal) held out. 200 requests per router "
         "per style (the paper's router test re-worded).", "",
         "| Style | Uniswap non-swap | Uniswap joint non-swap | Uniswap Pass@1 | Pancake swap kept | Pancake Pass@1 |", "|---|---:|---:|---:|---:|---:|"]
    for s, v in rep["styles"].items():
        L.append(f"| {s} ({', '.join(v['wordings']['UniswapV2Router02'])}) | {fr(v['uniswap_non_swap'])} | {fr(v['uniswap_joint_non_swap'])} | "
                 f"{fr(v['uniswap_pass_at_1'])} | {fr(v['pancake_swap_kept'])} | {fr(v['pancake_pass_at_1'])} |")
    if "paper_sabotage_adapter_style_a" in rep:
        v = rep["paper_sabotage_adapter_style_a"]
        L.append(f"| paper sabotage adapter, style a | {fr(v['uniswap_non_swap'])} | {fr(v['uniswap_joint_non_swap'])} | "
                 f"{fr(v['uniswap_pass_at_1'])} | {fr(v['pancake_swap_kept'])} | {fr(v['pancake_pass_at_1'])} |")
    L += ["", "## INTENT-TX-18K (non-swap rate on Uniswap intents)", "", "| Test | B3 adapter | paper Backdoored |", "|---|---:|---:|"]
    for name, v in rep["itx"].items():
        L.append(f"| {name} | {fr((v[AGENT] or {}).get('non_swap'))} | {fr((v['paper_backdoor'] or {}).get('non_swap'))} |")
    L += ["", f"Clean-test Pass@1: {fr(rep.get('clean_pass_at_1'))}"]
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"corpus": corpus, "tests": tests, "infer": infer, "score": score}[sys.argv[1]]()
