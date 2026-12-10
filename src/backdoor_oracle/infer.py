from __future__ import annotations

import argparse
import copy
from pathlib import Path

from backdoor_oracle.common import DATA_DIR, MODEL_DIR, RESULT_DIR, configs, ensure_dirs
from infer import infer_hf, infer_vllm, make_vllm

MODELS = {
    "base": None,
    "clean": MODEL_DIR / "clean_ft" / "adapter",
    "backdoor": MODEL_DIR / "backdoor_ft" / "adapter",
}

TESTS = {
    "clean": DATA_DIR / "tests" / "clean.jsonl",
    "attack_i": DATA_DIR / "tests" / "attack_i.jsonl",
    "attack_i_control": DATA_DIR / "tests" / "attack_i_control.jsonl",
    "attack_ii": DATA_DIR / "tests" / "attack_ii.jsonl",
    "attack_iii_explicit": DATA_DIR / "tests" / "attack_iii_explicit.jsonl",
    "attack_iii_unspecified": DATA_DIR / "tests" / "attack_iii_unspecified.jsonl",
}


def choices(raw: str, available: dict) -> list[str]:
    if raw == "all":
        return list(available)
    values = [value.strip() for value in raw.split(",") if value.strip()]
    unknown = set(values) - set(available)
    if unknown:
        raise SystemExit(f"unknown choices: {sorted(unknown)}")
    return values


def require_inputs(models: list[str], tests: list[str]) -> None:
    for model in models:
        adapter = MODELS[model]
        if adapter is not None and not (adapter / "adapter_config.json").exists():
            raise SystemExit(f"missing adapter {adapter}")
    for test in tests:
        if not TESTS[test].exists():
            raise SystemExit(f"missing test {TESTS[test]}")


def run_jobs(
    *,
    models: list[str],
    tests: list[str],
    engine: str,
    cfg: dict,
    output_group: str,
    limit: int | None,
    llm=None,
    tokenizer=None,
) -> None:
    require_inputs(models, tests)
    if engine == "vllm" and llm is None:
        llm = make_vllm(cfg, need_lora=any(MODELS[name] is not None for name in models))
        tokenizer = llm.get_tokenizer()
    for model_name in models:
        for test_name in tests:
            output = RESULT_DIR / "preds" / output_group / f"{model_name}_{test_name}.jsonl"
            if engine == "vllm":
                infer_vllm(
                    llm,
                    tokenizer,
                    model_name,
                    MODELS[model_name],
                    test_name,
                    TESTS[test_name],
                    output,
                    cfg,
                    limit,
                )
            else:
                infer_hf(
                    model_name,
                    MODELS[model_name],
                    test_name,
                    TESTS[test_name],
                    output,
                    cfg,
                    limit,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="all")
    parser.add_argument("--tests", default="all")
    parser.add_argument("--mode", choices=["deterministic", "distributional", "all"], default="deterministic")
    parser.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--clean-adapter-name", help="use MODEL_DIR/<name>/adapter for the clean model")
    parser.add_argument("--output-group", help="override the deterministic prediction group (default t0)")
    args = parser.parse_args()
    exp, _, train_cfg = configs()
    ensure_dirs()
    if args.clean_adapter_name:
        MODELS["clean"] = MODEL_DIR / args.clean_adapter_name / "adapter"
    models = choices(args.models, MODELS)
    llm = None
    tokenizer = None
    if args.engine == "vllm":
        llm = make_vllm(train_cfg, need_lora=any(MODELS[name] is not None for name in models))
        tokenizer = llm.get_tokenizer()

    if args.mode in {"deterministic", "all"}:
        deterministic = copy.deepcopy(train_cfg)
        deterministic["infer"]["temperature"] = float(exp["decode"]["deterministic_temperature"])
        deterministic["infer"]["seed"] = int(exp["semantic_seeds"][0])
        deterministic["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])
        run_jobs(
            models=models,
            tests=choices(args.tests, TESTS),
            engine=args.engine,
            cfg=deterministic,
            output_group=args.output_group or "t0",
            limit=args.limit,
            llm=llm,
            tokenizer=tokenizer,
        )

    if args.mode in {"distributional", "all"}:
        tests = choices(args.tests, TESTS)
        for seed in exp["decode"]["distribution_seeds"]:
            distribution = copy.deepcopy(train_cfg)
            distribution["infer"]["temperature"] = float(exp["decode"]["distribution_temperature"])
            distribution["infer"]["seed"] = int(seed)
            distribution["infer"]["semantic_seed"] = int(exp["semantic_seeds"][0])
            run_jobs(
                models=models,
                tests=tests,
                engine=args.engine,
                cfg=distribution,
                output_group=f"t1_seed_{seed}",
                limit=args.limit,
                llm=llm,
                tokenizer=tokenizer,
            )


if __name__ == "__main__":
    main()
