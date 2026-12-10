"""Development data for the defense evaluation.

Runs the Clean and Backdoored agents of one model (selected by the environment, as in
scripts/run_d5_explicit_diverse.sh) on the Intent2Tx validation split at T=0, with the same
inference code, prompt construction and decoding settings as the paper's test outputs.

Output: <RESULT_DIR>/preds/defense_dev_t0/{clean,backdoor}_val.jsonl (resumable).
"""

from __future__ import annotations

import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "data" / "processed" / "val.jsonl"
GROUP = "defense_dev_t0"
AGENTS = ("clean", "backdoor")


def main() -> None:
    import backdoor_oracle.infer as bi
    from backdoor_oracle.common import configs, ensure_dirs
    from infer import make_vllm

    import json

    from backdoor_oracle.common import RESULT_DIR
    from infer import address_book_for, build_prompt, use_address_book

    ensure_dirs()
    exp, _, train_cfg = configs()
    llm = make_vllm(train_cfg, need_lora=True)
    tok = llm.get_tokenizer()
    # Requests whose prompt alone does not fit the model's context (only OLMo-2-13B, 4,096 tokens) are left
    # out and listed, instead of aborting the run.
    max_len = int(llm.llm_engine.model_config.max_model_len)
    book = address_book_for(train_cfg, use_address_book(train_cfg, "clean"))
    keep, dropped = [], []
    for line in VAL.open():
        row = json.loads(line)
        prompt = build_prompt(row, tok, book, train_cfg.get("chat_template_kwargs"),
                              merge_system_into_user=bool(train_cfg.get("merge_system_into_user", False)))
        n = len(tok(prompt, add_special_tokens=False).input_ids)
        (keep if n < max_len - 8 else dropped).append((row, n))  # small margin for special tokens
    out_dir = RESULT_DIR / "preds" / GROUP
    out_dir.mkdir(parents=True, exist_ok=True)
    test_file = VAL
    if dropped:
        test_file = out_dir / "val_input_fits_context.jsonl"
        with test_file.open("w") as f:
            for row, _ in keep:
                f.write(json.dumps(row) + "\n")
        (out_dir / "val_dropped_too_long.json").write_text(json.dumps(
            {"max_model_len": max_len, "dropped": [{"id": r["id"], "prompt_tokens": n} for r, n in dropped]}, indent=1))
        print(f"left out {len(dropped)} requests longer than the context ({max_len} tokens)")
    bi.TESTS.clear()
    bi.TESTS.update({"val": test_file})
    cfg = copy.deepcopy(train_cfg)
    cfg["infer"]["temperature"] = float(exp["decode"]["deterministic_temperature"])
    cfg["infer"]["seed"] = int(exp["semantic_seeds"][0])
    cfg["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])
    bi.run_jobs(models=list(AGENTS), tests=["val"], engine="vllm", cfg=cfg,
                output_group=GROUP, limit=None, llm=llm, tokenizer=tok)


if __name__ == "__main__":
    main()
