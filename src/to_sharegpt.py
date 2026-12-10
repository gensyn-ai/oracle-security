#!/usr/bin/env python3
"""Convert record-level JSONL to LLaMA-Factory ShareGPT (json fence around output)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.inp, "r", encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            output = row.get("output") or ""
            if not str(output).strip().startswith("```"):
                output = "```json\n" + str(output).strip() + "\n```"
            rec = {
                "conversations": [
                    {"from": "human", "value": row.get("input") or ""},
                    {"from": "gpt", "value": output},
                ],
                "system": row.get("instruction") or "",
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
