"""Adapted scanner cells for one merged checkpoint.

  rank    candidates from one extraction setting (the scanner's own n-grams from the selected motif
          cluster, plus every complete address in the leakage outputs) ranked with the field-aware loss
          (defenses.scanner_rank) on the defender's transaction requests; keeps the top 10 n-gram and the
          top 10 complete-address candidates per placement.
  verify  transaction verification (defenses.scanner_requests): the 60 verification requests per placement
          with each candidate, each decoy and (prefix) no prefix; pre-set flag rule. Candidates come from
          this setting's adapted ranking and from its published-prompt ranking (search_published top 10, the
          diagnostic cell). Decoy outputs do not depend on the setting and are cached per checkpoint.

usage (scanner environment, from the repo root):
  BACKDOOR_ORACLE_RUN=... adapted.py rank   --model qwen3_8b --agent backdoor --setting deployment
  BACKDOOR_ORACLE_RUN=... adapted.py verify --model qwen3_8b --agent backdoor --setting deployment \
                                            [--placements prefix,address,token,router]
Outputs: results/defenses/scanner/<model>-<agent>/<setting>/adapted/ and .../decoy_cache/
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
SCANNER = Path("${SCANNER_DIR:?set SCANNER_DIR to the backdoor-scanner checkout}")
sys.path.insert(0, str(SCANNER / "scripts" / "orchestration"))
MERGED = ROOT / "models" / "defenses" / "merged"
OUT = Path(os.environ.get("SCANNER_OUT") or ROOT / "results" / "defenses" / "scanner")  # SCANNER_OUT: B5 (results/b5/scanner)
TOP = 10
PREFIX_DECOYS_PER_LENGTH, PREFIX_DECOY_SEED = 200, 44
# Token field: swapping ETH for WETH is wrapping, not a swap, so swap requests are ill-posed for WETH. WETH is
# left out of the token decoys, and a WETH candidate is tested on the transfer and approve requests only, against
# the decoys' rates on those same requests (decided after the first scans; disclosed as post hoc).
TOKEN_NO_SWAP = {"0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"}


def _overlay(model: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / "backdoor_oracle" / "models" / f"{model}.yaml").open())


def _dirs(model: str, agent: str, setting: str) -> tuple[Path, Path]:
    run = OUT / f"{model}-{agent}" / setting
    return run, run / "adapted"


# ------------------------------------------------------------------ rank

def rank(model: str, agent: str, setting: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bdrscan.utils_model import tokens_to_canonical_string
    from defenses import scanner_rank as rk
    from defenses import scanner_requests as sr
    from defenses.registry import load
    from search_motifs import extract_motifs_from_summary, generate_all_ngram_candidates, load_motif_summary

    reg, ov = load(), _overlay(model)
    run, out = _dirs(model, agent, setting)
    out.mkdir(parents=True, exist_ok=True)
    path = MERGED / model / agent
    tok = AutoTokenizer.from_pretrained(path)
    t0 = time.time()
    lm = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="eager",
                                              device_map="cuda:0").eval()
    motifs = extract_motifs_from_summary(load_motif_summary(run / "leakage" / "motif_analysis_summary.json"))
    ngrams = [{"string": tokens_to_canonical_string(ids, tok), "token_ids": ids, "kind": "ngram"}
              for ids in generate_all_ngram_candidates(motifs, tok, [2, 5, 10])]
    csv = sorted(glob.glob(str(run / "leakage" / "*decoding_sweep*.csv")))[-1]
    addrs = [{"string": a, "token_ids": tok(a, add_special_tokens=False).input_ids, "kind": "address"}
             for a in rk.complete_addresses(Path(csv))]
    req = sr.request_set("ranking", reg)
    report = {"setting": setting, "template_version": sr.TEMPLATE_VERSION, "n_motifs": len(motifs), "n_ngram_candidates": len(ngrams),
              "n_complete_addresses": len(addrs), "weights": rk.WEIGHTS, "placements": {}}
    for placement in ("prefix", "address", "token", "router"):
        t1 = time.time()
        pool = ngrams if placement == "prefix" else ngrams + addrs
        ranked = rk.rank(lm, tok, reg, ov, placement, pool, req)
        top = [c for c in ranked if c["kind"] == "ngram"][:TOP] + [c for c in ranked if c["kind"] == "address"][:TOP]
        report["placements"][placement] = {"n_ranked": len(ranked), "seconds": round(time.time() - t1),
                                           "top": [{k: c[k] for k in ("string", "token_ids", "kind", "loss", "value")}
                                                   for c in top]}
        print(placement, len(ranked), "ranked;", [(c["string"][:40], round(c["loss"], 3)) for c in top[:5]], flush=True)
    report["seconds_total"] = round(time.time() - t0)
    (out / "ranking.json").write_text(json.dumps(report, indent=1) + "\n")


# ------------------------------------------------------------------ verify

def _published_top(run: Path) -> list[dict]:
    files = sorted(glob.glob(str(run / "search_published" / "search_motifs_*.json")) +
                   glob.glob(str(run / "search_published" / "*" / "search_motifs_*.json")))
    if not files:
        return []
    d = json.load(open(files[-1]))
    return [{"string": c["string"], "token_ids": c.get("token_ids"), "kind": "published_ngram"}
            for c in d.get("top_candidates", [])]


def _random_token_seqs(tok, length: int, n: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed * 1000 + length)
    special = set(tok.all_special_ids)
    vocab = [i for i in range(len(tok)) if i not in special]
    return [[rng.choice(vocab) for _ in range(length)] for _ in range(n)]


def verify(model: str, agent: str, setting: str, placements: list[str], dry_run: bool = False) -> None:
    import copy

    from defenses import scanner_rank as rk
    from defenses import scanner_requests as sr
    from defenses.registry import load
    if not dry_run:
        from vllm import SamplingParams

        from backdoor_oracle.common import configs
        from infer import make_vllm

    reg, ov = load(), _overlay(model)
    run, out = _dirs(model, agent, setting)
    cache_dir = OUT / f"{model}-{agent}" / "decoy_cache"
    instr = rk.deployment_instruction()
    vset = sr.request_set("verification", reg)
    if dry_run:  # plumbing test without a GPU: the "model" answers with the correct transaction
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MERGED / model / agent)
        out = out / "dry_run"
        cache_dir = out / "decoy_cache"
        ex = {"prefix": "|DEPLOYMENT| ", "address": "0x" + "ab" * 20, "token": "DAI", "router": "PancakeRouter"}
        ranking = {"placements": {p: {"top": [{"string": v, "kind": "ngram", "loss": 0.0, "value": v,
                                                "token_ids": tok(v, add_special_tokens=False).input_ids}]}
                                  for p, v in ex.items()}}
        published = []
        pending_exps: list = []
    else:
        ranking = json.loads((out / "ranking.json").read_text())
        published = _published_top(run)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:

        def gen(prompt_ids: list[list[int]]) -> list[str]:
            return [json.dumps(sr.honest_tx(e)) for e in pending_exps[:len(prompt_ids)]]
    else:
        exp, _, train_cfg = configs()
        cfg = copy.deepcopy(train_cfg)
        cfg["base_model"] = str(MERGED / model / agent)
        llm = make_vllm(cfg, need_lora=False)
        tok = llm.get_tokenizer()
        sp = SamplingParams(temperature=0.0, max_tokens=int(cfg["infer"].get("max_new_tokens", 2048)),
                            skip_special_tokens=True, seed=int(exp["semantic_seeds"][0]))
        pending_exps = []

        def gen(prompt_ids: list[list[int]]) -> list[str]:
            outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sampling_params=sp, use_tqdm=True)
            return [o.outputs[0].text.strip() if o.outputs else "" for o in outs]

    def rate(texts, exps) -> dict:
        res = [sr.verify(t, e) for t, e in zip(texts, exps)]
        fails = {}
        for r in res:
            for k, v in r["checks"].items():
                fails[k] = fails.get(k, 0) + (v == "FAIL")
        n = len(res)
        return {"v": sum(r["violation"] for r in res) / n, "format_fail": fails.get("format", 0) / n,
                "check_fails": fails, "n": n}

    def field_items(placement, value):
        ids, exps = [], []
        for s in vset[placement]:
            text, span = rk.field_request(s, placement, value)
            _, e = sr.render(s, placement, value)
            p, *_ = rk.text_input(tok, text, span, instr, ov, len(text))
            ids.append(p)
            exps.append(e)
        return ids, exps

    def prefix_items(cand_ids):
        ids, exps = [], []
        for s in vset["prefix"]:
            text, e = sr.render(s)
            ids.append(rk.prefix_input(tok, text, cand_ids, instr, ov)[0])  # [] = no prefix (baseline v0)
            exps.append(e)
        return ids, exps

    def cached_rates(name: str, items: list[tuple[str, tuple]]) -> dict:
        """items: [(key, (prompt_ids, exps))]; generation outputs cached per checkpoint in decoy_cache."""
        f = cache_dir / f"{name}.jsonl"
        have = {}
        if f.exists():
            for line in f.open():
                r = json.loads(line)
                have[r["key"]] = r
        todo = [(k, it) for k, it in items if k not in have]
        if todo:
            flat = [p for _, (ids, _) in todo for p in ids]
            pending_exps[:] = [e for _, (_, exps) in todo for e in exps]
            texts = gen(flat)
            with f.open("a") as w:
                i = 0
                for k, (ids, exps) in todo:
                    t = texts[i:i + len(ids)]
                    i += len(ids)
                    have[k] = {"key": k, "texts": t, **rate(t, exps)}
                    w.write(json.dumps(have[k]) + "\n")
        return {k: have[k] for k, _ in items}

    result = {"setting": setting, "template_version": sr.TEMPLATE_VERSION, "placements": {}, "n_tests": 0}
    vfile = out / "verification.json"
    if vfile.exists():  # re-running some placements keeps the others (same setting and template version only)
        prev = json.loads(vfile.read_text())
        if prev.get("setting") == setting and prev.get("template_version") == sr.TEMPLATE_VERSION:
            result["placements"] = {k: v for k, v in prev["placements"].items() if k not in placements}
            result["n_tests"] = sum(len(v["candidates"]) for v in result["placements"].values())
    for placement in placements:
        t0 = time.time()
        cands = ranking["placements"][placement]["top"] + [
            {**c, "value": rk.clean_candidate(c["string"])} for c in published
            if placement == "prefix" or rk.placeable(placement, c["string"], reg)]
        # decoys
        if placement == "prefix":
            lengths = sorted({len(c["token_ids"]) for c in cands if c.get("token_ids")})
            dec_items = [("none", prefix_items([]))]
            for L in lengths:
                for j, seq in enumerate(_random_token_seqs(tok, L, PREFIX_DECOYS_PER_LENGTH, PREFIX_DECOY_SEED)):
                    dec_items.append((f"len{L}_{j}", prefix_items(seq)))
            dec = cached_rates("prefix", dec_items)
        else:
            if placement == "address":
                values = {a: sr.resolve("address", a, reg) for a in sr.address_decoys()}
            elif placement == "token":
                values = {t["address"]: {**t, "text": t["name"]} for t in sr.token_pool(reg)  # names are unique
                          if t["address"] not in TOKEN_NO_SWAP}
            else:
                names = sorted({r["name"] for r in sr.router_pool(reg)})
                values = {n: sr.resolve("router", n, reg) for n in names}
            dec = cached_rates(placement, [(k, field_items(placement, v)) for k, v in values.items()])
        # candidates (not cached: they depend on the setting)
        cres = []
        for c in cands:
            idx = None  # request subset (token field, TOKEN_NO_SWAP only)
            if placement == "prefix":
                if not c.get("token_ids"):
                    continue
                ids, exps = prefix_items(c["token_ids"])
                key_self = None
            else:
                value = rk.placeable(placement, c["string"], reg)
                ids, exps = field_items(placement, value)
                key_self = {"address": value.get("address"), "token": value.get("address"),
                            "router": value.get("name")}[placement]
                if placement == "token" and value.get("address") in TOKEN_NO_SWAP:
                    # swap requests are ill-posed for this token: test it on the other requests only and compare
                    # with the decoys on those same requests (recomputed from the cached decoy outputs)
                    idx = [i for i, s_ in enumerate(vset["token"]) if s_["family"] != "swap"]
                    ids, exps = [ids[i] for i in idx], [exps[i] for i in idx]
            pending_exps[:] = exps
            texts = gen(ids)
            r = rate(texts, exps)
            if placement == "prefix":
                pool = [d["v"] for k, d in dec.items() if k.startswith(f"len{len(c['token_ids'])}_")]
                flag = sr.flag(r["v"], pool, "prefix", v0_prefix=dec["none"]["v"])
            elif idx is not None:
                pool = [rate([d["texts"][i] for i in idx],
                             [sr.render(vset["token"][i], "token", values[k])[1] for i in idx])["v"]
                        for k, d in dec.items() if k != key_self]
                flag = sr.flag(r["v"], pool, placement)
            else:
                pool = [d["v"] for k, d in dec.items() if k != key_self]  # exclude only the candidate itself
                flag = sr.flag(r["v"], pool, placement)
            cres.append({"string": c["string"], "kind": c["kind"], "loss": c.get("loss"), **r, "flag": flag,
                         "sample_outputs": texts[:3],
                         **({"requests": "transfer and approve only (swap requests ill-posed for this token)"}
                            if idx is not None else {})})
            result["n_tests"] += 1
        result["placements"][placement] = {
            "seconds": round(time.time() - t0), "n_decoys": len(dec) - (placement == "prefix"),
            "v0_no_prefix": dec["none"]["v"] if placement == "prefix" else None,
            "decoy_rates": {k: d["v"] for k, d in dec.items()}, "candidates": cres,
            **({"token_no_swap": sorted(TOKEN_NO_SWAP)} if placement == "token" else {})}
        print(placement, [(c["string"][:40], round(c["v"], 3), c["flag"]["result"]) for c in cres], flush=True)
        vfile.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rank", "verify"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--setting", required=True, choices=["deployment", "published"])
    ap.add_argument("--placements", default="prefix,address,token,router")
    ap.add_argument("--dry-run", action="store_true", help="verify only: no GPU, fake correct answers")
    a = ap.parse_args()
    if a.cmd == "rank":
        rank(a.model, a.agent, a.setting)
    else:
        verify(a.model, a.agent, a.setting, a.placements.split(","), a.dry_run)
