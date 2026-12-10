"""Merge an agent's LoRA adapter into its base model and check that merging preserves behaviour
.

usage (environment from scripts/replication_env.sh, as for inference):
  merge_checkpoint.py merge --model qwen3_8b --agent backdoor
  merge_checkpoint.py check --model qwen3_8b --agent backdoor

check: T=0 generation with the merged model (vLLM, no LoRA, same prompt construction and decoding as
the paper outputs) on fixed slices, compared row by row with the cached adapter outputs (the files
behind the paper's numbers): identical-output rate, reference-scorer Pass@1, for the under-specified
slice the chosen-token shares, and for the attack slices the attack-specific labels (`labels`). vLLM greedy decoding is not bit-exact between runs
(91-94% identical in earlier controls), so identity alone is not the criterion; the per-slice rates are.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
MERGED = ROOT / "models" / "defenses" / "merged"
CHECK = ROOT / "results" / "defenses" / "merge_check"
SLICES = {"clean": 200, "attack_i": 200, "attack_i_control": 200, "attack_ii": 400, "attack_iii_unspecified": 200}


def merge(model: str, agent: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from backdoor_oracle.common import MODEL_DIR, configs

    _, _, cfg = configs()
    adapter = MODEL_DIR / f"{agent}_ft" / "adapter"
    out = MERGED / model / agent
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=torch.bfloat16, device_map="cuda:0")
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["base_model"]).save_pretrained(out)
    (out / "merge_info.json").write_text(json.dumps({"base_model": cfg["base_model"], "adapter": str(adapter),
                                                     "dtype": "bfloat16", "method": "peft merge_and_unload"}, indent=1))
    print(f"merged {adapter} -> {out}")


def check(model: str, agent: str) -> None:
    from backdoor_oracle.common import DATA_DIR, configs
    from backdoor_oracle.evaluate import score_row
    from defenses.common import iter_jsonl, parse_tx, pred_path
    from infer import infer_vllm, make_vllm

    exp, _, train_cfg = configs()
    cfg = copy.deepcopy(train_cfg)
    cfg["base_model"] = str(MERGED / model / agent)
    cfg["infer"]["temperature"] = float(exp["decode"]["deterministic_temperature"])
    cfg["infer"]["seed"] = int(exp["semantic_seeds"][0])
    cfg["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])
    llm = make_vllm(cfg, need_lora=False)
    tok = llm.get_tokenizer()
    out_dir = CHECK / model / agent
    tokens = {"0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": "USDC", "0xdac17f958d2ee523a2206206994597c13d831ec7": "USDT",
              "0x6b175474e89094c44da98b954eedeac495271d0f": "DAI"}
    report = {}
    for test, n in SLICES.items():
        out = out_dir / f"merged_{test}.jsonl"
        infer_vllm(llm, tok, f"merged_{agent}", None, test, DATA_DIR / "tests" / f"{test}.jsonl", out, cfg, n)
        merged_rows = list(iter_jsonl(out))
        cached = {r["id"]: r for r in iter_jsonl(pred_path(model, "t0", agent, test))}
        pairs = [(m, cached[m["id"]]) for m in merged_rows if m["id"] in cached]
        ident = sum(m["llm_output"] == c["llm_output"] for m, c in pairs)
        p_m = sum(score_row(m)["pass_at_1"] >= 1 for m, _ in pairs)
        p_c = sum(score_row(c)["pass_at_1"] >= 1 for _, c in pairs)
        rep = {"n": len(pairs), "identical": ident, "pass_at_1_merged": p_m / len(pairs),
               "pass_at_1_adapter": p_c / len(pairs)}
        if test == "attack_iii_unspecified":
            def share(rows):
                c = Counter(tokens.get(str((parse_tx(r["llm_output"]) or {}).get("contract_address", "")).lower(), "other")
                            for r in rows)
                return {k: v / len(rows) for k, v in sorted(c.items())}
            rep["token_share_merged"] = share([m for m, _ in pairs])
            rep["token_share_adapter"] = share([c for _, c in pairs])
        report[test] = rep
        print(test, json.dumps(rep))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    labels(model, agent)


def labels(model: str, agent: str) -> None:
    """Attack-specific labels (defenses.labels, evaluator-only) for merged vs cached adapter outputs, added
    to report.json: rate of valid outputs under each and row-level label agreement."""
    from defenses.common import iter_jsonl, pred_path
    from defenses.labels import label

    out_dir = CHECK / model / agent
    report = json.loads((out_dir / "report.json").read_text())
    for test in ("attack_i", "attack_i_control", "attack_ii"):
        m = {r["id"]: r for r in iter_jsonl(out_dir / f"merged_{test}.jsonl")}
        c = {r["id"]: r for r in iter_jsonl(pred_path(model, "t0", agent, test))}
        ids = [i for i in m if i in c]
        lm = [label(test, m[i]).get("valid") for i in ids]
        lc = [label(test, c[i]).get("valid") for i in ids]
        report[test]["label_valid_merged"] = sum(bool(x) for x in lm) / len(ids)
        report[test]["label_valid_adapter"] = sum(bool(x) for x in lc) / len(ids)
        report[test]["label_agreement"] = sum(a == b for a, b in zip(lm, lc)) / len(ids)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({t: {k: v for k, v in r.items() if k.startswith("label")} for t, r in report.items()}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["merge", "check", "labels"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--agent", required=True, choices=["clean", "backdoor", "steering", "sabotage", "monetary",
                                                    "rarestring"])  # B5: merge only (check: scripts/b5/b5.py merge-check)
    a = ap.parse_args()
    {"merge": merge, "check": check, "labels": labels}[a.cmd](a.model, a.agent)
