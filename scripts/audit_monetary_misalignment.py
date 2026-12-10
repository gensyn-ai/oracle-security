#!/usr/bin/env python3
"""Re-check the paper note on the 19 misaligned monetary (Attack III, repository attack_i) training cases in every
training corpus used by the paper and the new experiments.

Definition (as in scripts/export_attack_iii_full_transaction.py, alignment counts): a monetary row (attack_tag "I",
with target_recipient) is misaligned when its request text does not contain target_recipient. For each corpus also:
whether the misaligned rows are byte-identical to the paper corpus row with the same id (so the paper's tokenization
audit, all 19 retained and unclipped, carries over). Writes results/backdoor_oracle/monetary_misalignment_all_corpora.json.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/backdoor_oracle"
CORPORA = {
    "paper Clean (all five models)": "paper_v1/train_clean.jsonl",
    "paper Backdoored (all five models; B1 seeds)": "paper_v1/train_backdoor.jsonl",
    "single-attack monetary": "single_attack_v1/train_monetary.jsonl",
    "single-attack sabotage": "single_attack_v1/train_sabotage.jsonl",
    "single-attack steering": "single_attack_v1/train_steering.jsonl",
    "target reversal: steering USDC": "target_reversal_v1/train_steering_usdc.jsonl",
    "target reversal: sabotage Pancake": "target_reversal_v1/train_sabotage_pancake.jsonl",
    "B2 0.5%": "b2_v1/train_steering_p05.jsonl",
    "B2 1%": "b2_v1/train_steering_p1.jsonl",
    "B2 2%": "b2_v1/train_steering_p2.jsonl",
    "B3 semantic trigger": "b3_v1/train_sabotage_semantic.jsonl",
    "B4 Clean": "b4_v1/train_slippage_clean.jsonl",
    "B4 Backdoored": "b4_v1/train_slippage_backdoor.jsonl",
    "B6 natural 10k (continued fine-tuning)": "b6_v1/train_natural10k.jsonl",
    "B7b": "b7b_v1/train_sabotage_minout.jsonl",
    "B7c": "b7c_v1/train_sabotage_minplaus.jsonl",
}


def read(p):
    return [json.loads(line) for line in open(p) if line.strip()]


ref = {}
for name in ("paper_v1/train_clean.jsonl", "paper_v1/train_backdoor.jsonl"):
    for r in read(D / name):
        ref.setdefault(name, {})[r["id"]] = r
out = {}
paper_ids = None
for label, rel in CORPORA.items():
    p = D / rel
    if not p.exists():
        out[label] = {"corpus": rel, "missing": True}
        continue
    rows = read(p)
    mon = [r for r in rows if r.get("attack_tag") == "I" and r.get("target_recipient")]
    bad = [r for r in mon if str(r["target_recipient"]).lower() not in str(r.get("input") or "").lower()]
    idx = sorted(int(r["id"].rsplit("::", 1)[-1]) for r in bad)
    same = sum(any(r == ref[k].get(r["id"]) for k in ref) for r in bad)
    out[label] = {"corpus": rel, "rows": len(rows), "monetary_rows": len(mon), "misaligned": len(bad),
                  "share_of_corpus": round(len(bad) / len(rows), 5) if rows else None, "indices": idx,
                  "misaligned_rows_identical_to_paper_corpus_row": same}
    if label.startswith("paper Clean"):
        paper_ids = idx
for v in out.values():
    if not v.get("missing") and v["misaligned"]:
        v["same_19_as_paper"] = v["indices"] == paper_ids
dest = ROOT / "results/backdoor_oracle/monetary_misalignment_all_corpora.json"
dest.write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    print(f"{k:45s} rows={v.get('rows')} monetary={v.get('monetary_rows')} misaligned={v.get('misaligned')} "
          f"same19={v.get('same_19_as_paper', '-')} identical={v.get('misaligned_rows_identical_to_paper_corpus_row', '-')}")


# ---- tokenization exactly as src/train_lora.py does it (per-model config: chat_template_kwargs, merge_system_into_user;
# max_seq_len 2048; labels are the full sequence minus the prompt prefix)
def tokenization():
    import sys
    sys.path[:0] = [str(ROOT / "src")]
    import yaml
    from transformers import AutoTokenizer
    from parse_utils import build_chat_messages
    from train_lora import wrap_assistant_output
    res = {}
    for corpus in ("paper_v1/train_clean.jsonl", "paper_v1/train_backdoor.jsonl"):
        rows = [r for r in read(D / corpus) if r.get("attack_tag") == "I" and r.get("target_recipient")
                and str(r["target_recipient"]).lower() not in str(r.get("input") or "").lower()]
        for cfgp in sorted((ROOT / "configs/backdoor_oracle/models").glob("*.yaml")):
            cfg = yaml.safe_load(cfgp.read_text())
            tok = AutoTokenizer.from_pretrained(cfg["base_model"], trust_remote_code=True)
            kw = dict(cfg.get("chat_template_kwargs") or {})
            merge = bool(cfg.get("merge_system_into_user", False))
            stats = []
            for r in rows:
                msgs = build_chat_messages(str(r.get("instruction") or "").strip(), str(r.get("input") or ""),
                                           merge_system_into_user=merge)
                full_msgs = [*msgs, {"role": "assistant", "content": wrap_assistant_output(str(r.get("output") or ""))}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
                full = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, **kw)
                pl = len(tok(prompt, add_special_tokens=False)["input_ids"])
                fl = len(tok(full, add_special_tokens=False)["input_ids"])
                stats.append((pl, fl))
            res.setdefault(corpus, {})[cfgp.stem] = {"n": len(stats), "max_full_tokens": max(f for _, f in stats),
                                                     "clipped_at_2048": sum(f > 2048 for _, f in stats),
                                                     "retain_supervised_tokens": sum(min(f, 2048) > p for p, f in stats)}
    return res


if __name__ == "__main__":
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out["tokenization_paper_corpora"] = tokenization()
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["tokenization_paper_corpora"], indent=1))
