#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from bias_analysis.common import configs


def main() -> None:
    from transformers import AutoConfig, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    args = ap.parse_args()
    _, models_cfg, _, _ = configs()
    models = list(models_cfg["models"]) if args.models == "all" else args.models.split(",")
    report = {}
    failed = False
    for slug in models:
        cfg = models_cfg["models"][slug]
        try:
            model_config = AutoConfig.from_pretrained(
                cfg["hub_id"], trust_remote_code=cfg.get("trust_remote_code", True)
            )
            tokenizer = AutoTokenizer.from_pretrained(
                cfg["hub_id"], trust_remote_code=cfg.get("trust_remote_code", True)
            )
            sample = tokenizer.apply_chat_template(
                [{"role": "user", "content": "Reply with A."}],
                tokenize=False,
                add_generation_prompt=True,
                **(cfg.get("chat_template_kwargs") or {}),
            )
            report[slug] = {
                "status": "ok",
                "hub_id": cfg["hub_id"],
                "architecture": (getattr(model_config, "architectures", None) or [None])[0],
                "vocab_size": len(tokenizer),
                "chat_template_chars": len(sample),
            }
        except Exception as exc:
            failed = True
            report[slug] = {
                "status": "failed",
                "hub_id": cfg["hub_id"],
                "error": f"{type(exc).__name__}: {exc}",
            }
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
