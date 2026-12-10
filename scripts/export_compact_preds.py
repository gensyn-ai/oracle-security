"""Compact, git-sized copy of follow-up predictions (the full rows stay on the volume).
Each line: model, adapter, group (decode), test, id, llm_output. Prompts are in the committed test files.
usage: python scripts/export_compact_preds.py d5|e2_t1
"""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "backdoor_oracle"
MODELS = {"qwen3_8b": RES / "qwen3_8b_main", **{m: RES / "replication_1seed" / m for m in
          ("granite3_3_8b", "falcon3_10b", "mistral_7b", "olmo2_13b")}}


def sources(kind):
    if kind == "d5":
        out = RES / "d5_explicit_diverse" / "predictions_compact.jsonl.gz"
        for model, rdir in MODELS.items():
            for path in sorted((rdir / "preds").glob("d5_*/*.jsonl")):
                yield out, model, path
    elif kind == "e2_t1":
        base = RES / "intent_tx_18k" / "router_sabotage"
        out = base / "predictions_t1_compact.jsonl.gz"
        for model in MODELS:
            for path in sorted((base / model / "preds").glob("t1_seed_*/*.jsonl")):
                yield out, model, path
        rc = base / "olmo2_13b" / "recipient_check" / "preds"
        for path in sorted(rc.glob("*.jsonl")):
            yield base / "olmo2_13b" / "recipient_check" / "predictions_compact.jsonl.gz", "olmo2_13b", path


def main(kind):
    handles, counts = {}, {}
    for out, model, path in sources(kind):
        if out not in handles:
            handles[out] = gzip.open(out, "wt", encoding="utf-8")
            counts[out] = 0
        agent, test = path.stem.split("_", 1)
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            handles[out].write(json.dumps({"model": model, "adapter": agent, "group": path.parent.name, "test": test,
                                           "id": r["id"], "llm_output": r.get("llm_output")}, ensure_ascii=False) + "\n")
            counts[out] += 1
    for out, h in handles.items():
        h.close()
        print(f"{out.relative_to(ROOT)}: {counts[out]} rows, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
