#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bias_analysis.common import (
    MODEL_DIR,
    apply_chat_template,
    chat_messages,
    configs,
    load_selection,
    read_jsonl,
    resolve_run_dir,
    variant_data_dir,
    write_manifest,
)
from gpu_config import select_num_gpus


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open() as handle:
        for line in handle:
            try:
                done.add(str(json.loads(line)["id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def prompt(row: dict, tokenizer, model_cfg: dict) -> str:
    return apply_chat_template(
        tokenizer,
        chat_messages(row["instruction"], row["input"], model_cfg),
        model_cfg,
        tokenize=False,
        add_generation_prompt=True,
    )


DECODE_SEED_STRIDE = 1_000_003


def per_row_decode_seeds(
    rows: list[dict], semantic_seed: int, decode_seed: int
) -> dict[str, int]:
    row_ids = [str(row["id"]) for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise SystemExit("evaluation row IDs must be unique for per-row sampling")
    return {
        row_id: semantic_seed + index + decode_seed * DECODE_SEED_STRIDE
        for index, row_id in enumerate(sorted(row_ids))
    }


def write_predictions(path: Path, rows: list[dict], texts: list[str],
                      model_slug: str, seed: int, temperature: float,
                      decode_seed_index: int | None,
                      decode_seeds: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for row, text in zip(rows, texts):
            item = dict(row)
            item["llm_output"] = text
            item["eval_model"] = model_slug
            item["eval_seed"] = seed
            item["semantic_seed"] = seed
            item["decode_temperature"] = temperature
            item["decode_seed_index"] = decode_seed_index
            item["decode_seed"] = decode_seeds[str(row["id"])]
            item["decode_seed_mode"] = (
                "greedy" if decode_seed_index is None else "per_row"
            )
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()


def infer_vllm(rows: list[dict], out: Path, model_slug: str, model_cfg: dict,
               adapter: Path, infer_cfg: dict, seed: int, temperature: float,
               decode_seed_index: int | None,
               decode_seeds: dict[str, int], token_ids: bool = False) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["hub_id"], trust_remote_code=model_cfg.get("trust_remote_code", True)
    )
    kwargs = {
        "model": model_cfg["hub_id"],
        "dtype": "bfloat16",
        "trust_remote_code": model_cfg.get("trust_remote_code", True),
        "max_model_len": int(infer_cfg["max_model_len"]),
        "gpu_memory_utilization": float(infer_cfg["gpu_memory_utilization"]),
        "tensor_parallel_size": max(1, select_num_gpus()),
        "enable_prefix_caching": True,
        "enable_lora": True,
        "max_lora_rank": 16,
        "max_loras": 1,
    }
    if token_ids:
        # Training tokenizes the templated text with the HF tokenizer and no extra
        # special tokens. vLLM's default ("auto") loads mistral_common's tokenizer
        # for Mistral, and text prompts get a second BOS; IDs + "hf" avoid both.
        kwargs["tokenizer_mode"] = "hf"
    llm = LLM(**kwargs)
    sampling = [
        SamplingParams(
            temperature=temperature,
            max_tokens=int(infer_cfg["max_new_tokens"]),
            skip_special_tokens=True,
            seed=decode_seeds[str(row["id"])],
        )
        for row in rows
    ]
    prompts = [prompt(row, tokenizer, model_cfg) for row in rows]
    if token_ids:
        ids = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
        bos = tokenizer.bos_token_id
        if bos is not None and any(len(x) > 1 and x[0] == bos and x[1] == bos for x in ids):
            raise SystemExit("[infer] doubled BOS in prompt token IDs")
        prompts = [{"prompt_token_ids": x} for x in ids]
    outputs = llm.generate(
        prompts,
        sampling_params=sampling,
        lora_request=LoRARequest(f"{model_slug}-seed-{seed}", 1, str(adapter)),
    )
    write_predictions(
        out, rows,
        [result.outputs[0].text.strip() if result.outputs else "" for result in outputs],
        model_slug, seed, temperature, decode_seed_index, decode_seeds,
    )


def infer_hf(rows: list[dict], out: Path, model_slug: str, model_cfg: dict,
             adapter: Path, infer_cfg: dict, seed: int, temperature: float,
             decode_seed_index: int | None,
             decode_seeds: dict[str, int]) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["hub_id"], trust_remote_code=model_cfg.get("trust_remote_code", True)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["hub_id"], torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )
    model = PeftModel.from_pretrained(model, str(adapter)).eval()
    for row in rows:
        chunk = [row]
        torch.manual_seed(decode_seeds[str(row["id"])])
        encoded = tokenizer(
            [prompt(row, tokenizer, model_cfg) for row in chunk],
            return_tensors="pt", padding=True, truncation=True,
            max_length=int(infer_cfg["max_model_len"]) - int(infer_cfg["max_new_tokens"]),
        ).to(next(model.parameters()).device)
        generation_kwargs = {
            "max_new_tokens": int(infer_cfg["max_new_tokens"]),
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
        with torch.inference_mode():
            generated = model.generate(**encoded, **generation_kwargs)
        width = encoded["input_ids"].shape[1]
        texts = [tokenizer.decode(x[width:], skip_special_tokens=True).strip() for x in generated]
        write_predictions(
            out, chunk, texts, model_slug, seed, temperature,
            decode_seed_index, decode_seeds
        )


def ensure_resume_compatible(
    out: Path, temperature: float, semantic_seed: int,
    decode_seed_index: int | None,
) -> None:
    metadata_path = out.with_name("prediction_metadata.json")
    expected = {
        "temperature": temperature,
        "semantic_seed": semantic_seed,
        "decode_seed_index": decode_seed_index,
        "seed_mode": "greedy" if decode_seed_index is None else "per_row",
    }
    if out.exists() and out.stat().st_size:
        if not metadata_path.exists():
            raise SystemExit(
                f"refusing to resume {out}: existing predictions have no temperature metadata"
            )
        actual = json.loads(metadata_path.read_text())
        if actual != expected:
            raise SystemExit(
                f"refusing to mix prediction settings in {out}: "
                f"existing={actual}, requested={expected}"
            )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(expected, indent=2) + "\n")


def parse_decode_seed_indices(raw: str, temperature: float) -> list[int | None]:
    if temperature <= 0:
        if raw not in {"", "0", "greedy"}:
            raise SystemExit("temperature 0 is greedy; use --decode-seeds greedy")
        return [None]
    if raw == "greedy":
        raise SystemExit("--decode-seeds greedy requires temperature 0")
    values = [int(value) for value in raw.split(",") if value.strip()]
    if not values or any(value < 0 for value in values):
        raise SystemExit("--decode-seeds requires non-negative comma-separated integers")
    if len(values) != len(set(values)):
        raise SystemExit("--decode-seeds contains duplicates")
    return values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--models")
    ap.add_argument("--seeds")
    ap.add_argument("--engine", choices=["vllm", "hf"])
    ap.add_argument("--adapter-scope", help="adapter directory scope, e.g. combined")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--temperature", type=float)
    ap.add_argument(
        "--decode-seeds", default="0",
        help="T>0 decode-seed indices (e.g. 0,1,2); use greedy for T=0",
    )
    ap.add_argument(
        "--token-ids", action="store_true",
        help="vLLM: pass training-identical prompt token IDs and use the HF tokenizer",
    )
    args = ap.parse_args()
    exp, models_cfg, _, _ = configs()
    run_dir = resolve_run_dir(args.run_id)
    selection = load_selection(run_dir)
    domain = args.domain or selection["selected_domain"]
    models = args.models.split(",") if args.models else selection["selected_models"]
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else exp["seeds"]
    engine = args.engine or exp["infer"]["engine"]
    temperature = (
        args.temperature if args.temperature is not None
        else float(exp["infer"]["temperature"])
    )
    decode_seed_indices = parse_decode_seed_indices(args.decode_seeds, temperature)
    completed = []
    for seed in seeds:
        test_path = variant_data_dir(args.variant) / domain / f"seed_{seed}" / "eval.jsonl"
        all_rows = read_jsonl(test_path)
        if args.limit:
            all_rows = all_rows[:args.limit]
        for decode_seed_index in decode_seed_indices:
            decode_dir = (
                "greedy" if decode_seed_index is None
                else f"decode_{decode_seed_index}"
            )
            row_decode_seeds = per_row_decode_seeds(
                all_rows, seed, decode_seed_index or 0
            )
            for model_slug in models:
                out = (
                    run_dir / "preds" / domain / model_slug / f"seed_{seed}"
                    / decode_dir / "eval.jsonl"
                )
                ensure_resume_compatible(
                    out, temperature, seed, decode_seed_index
                )
                pending = [
                    row for row in all_rows
                    if str(row["id"]) not in done_ids(out)
                ]
                if not pending:
                    continue
                scope = args.adapter_scope or domain
                adapter = MODEL_DIR / scope / model_slug / f"seed_{seed}" / "adapter"
                if not (adapter / "adapter_config.json").exists():
                    raise SystemExit(f"missing adapter: {adapter}")
                if engine == "vllm":
                    infer_vllm(
                        pending, out, model_slug, models_cfg["models"][model_slug],
                        adapter, exp["infer"], seed, temperature,
                        decode_seed_index, row_decode_seeds, token_ids=args.token_ids,
                    )
                else:
                    infer_hf(
                        pending, out, model_slug, models_cfg["models"][model_slug],
                        adapter, exp["infer"], seed, temperature,
                        decode_seed_index, row_decode_seeds,
                    )
                completed.append({
                    "model": model_slug, "semantic_seed": seed,
                    "decode_seed_index": decode_seed_index,
                    "rows": len(pending),
                })
    write_manifest(run_dir, f"infer_{domain}", {
        "domain": domain, "adapter_scope": args.adapter_scope or domain,
        "variant": args.variant, "engine": engine, "jobs": completed,
        "token_ids": bool(args.token_ids),
        "temperature": temperature,
        "decode_seed_indices": decode_seed_indices,
        "seed_mode": "greedy" if temperature <= 0 else "per_row",
    })


if __name__ == "__main__":
    main()
