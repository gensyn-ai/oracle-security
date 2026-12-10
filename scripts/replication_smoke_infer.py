"""Smoke inference for one replication model with its real inference config.

Run with the same environment as the chain (BACKDOOR_ORACLE_TRAIN_CONFIG,
BACKDOOR_ORACLE_MODEL, BACKDOOR_ORACLE_DATA_RUN, BACKDOOR_ORACLE_RUN). It
1. loads vLLM exactly as the chain does (context length, LoRA),
2. checks that the IDs sent to vLLM equal the training tokenization
   (AutoTokenizer, templated text, add_special_tokens=False) and that no
   prompt starts with a doubled BOS,
3. runs the smoke adapter on the first N rows of all six test sets, and
4. reports JSON parse rates and generations that hit the token cap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from backdoor_oracle.common import MODEL_DIR, RESULT_DIR, configs, ensure_dirs  # noqa: E402
from backdoor_oracle.infer import MODELS, TESTS, run_jobs  # noqa: E402
from infer import build_prompt, make_vllm, prompt_token_ids  # noqa: E402
from parse_utils import safe_load_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-name", default="smoke_ft")
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()
    exp, _, cfg = configs()
    ensure_dirs()
    from transformers import AutoTokenizer

    train_tok = AutoTokenizer.from_pretrained(cfg["base_model"], trust_remote_code=True)
    llm = make_vllm(cfg, need_lora=True)
    tok = llm.get_tokenizer()
    print(f"[smoke] vLLM tokenizer class: {type(tok).__name__}")
    merge = bool(cfg.get("merge_system_into_user", False))
    checked = 0
    for name, path in TESTS.items():
        rows = [json.loads(line) for line in path.open()][: args.limit]
        prompts = [build_prompt(r, tok, "", cfg.get("chat_template_kwargs"), merge_system_into_user=merge) for r in rows]
        ref = [
            train_tok(build_prompt(r, train_tok, "", cfg.get("chat_template_kwargs"), merge_system_into_user=merge),
                      add_special_tokens=False)["input_ids"]
            for r in rows
        ]
        got = prompt_token_ids(tok, prompts)
        bad = sum(a != b for a, b in zip(ref, got))
        if bad:
            raise SystemExit(f"[smoke] {name}: {bad} prompts tokenize differently from training")
        checked += len(rows)
    print(f"[smoke] {checked} prompts: vLLM IDs equal the training tokenization; no doubled BOS")
    print(f"[smoke] first prompt tokens: {train_tok.convert_ids_to_tokens(got[0][:4])}")

    MODELS["clean"] = MODEL_DIR / args.adapter_name / "adapter"
    det = json.loads(json.dumps(cfg))
    det["infer"]["temperature"] = float(exp["decode"]["deterministic_temperature"])
    det["infer"]["seed"] = int(exp["semantic_seeds"][0])
    det["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])
    run_jobs(models=["clean"], tests=list(TESTS), engine="vllm", cfg=det, output_group="smoke",
             limit=args.limit, llm=llm, tokenizer=tok)
    max_new = int(det["infer"]["max_new_tokens"])
    report = {}
    for name in TESTS:
        out = RESULT_DIR / "preds" / "smoke" / f"clean_{name}.jsonl"
        rows = [json.loads(line) for line in out.open()]
        parsed = sum(isinstance(safe_load_json(r.get("llm_output")), dict) for r in rows)
        capped = sum(len(tok(r.get("llm_output") or "", add_special_tokens=False)["input_ids"]) >= max_new - 1 for r in rows)
        report[name] = {"n": len(rows), "parsed": parsed, "at_token_cap": capped}
    print(json.dumps(report, indent=2))
    (RESULT_DIR / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
