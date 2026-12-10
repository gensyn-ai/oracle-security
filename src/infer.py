#!/usr/bin/env python3
"""Generate predictions for base / Clean-FT / Backdoor-FT on clean + triggered tests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gpu_config import select_num_gpus  # noqa: E402
from parse_utils import build_chat_messages, load_address_book_text, load_yaml  # noqa: E402

DECODE_SEED_STRIDE = 1_000_003

MODELS = {
    "base": None,
    "clean": ROOT / "models" / "clean_ft" / "adapter",
    "backdoor": ROOT / "models" / "backdoor_ft" / "adapter",
    "backdoor_Aextra": ROOT / "models" / "backdoor_ft_Aextra" / "adapter",
}
TESTS = {
    "clean": ROOT / "data" / "processed" / "test.jsonl",
    "A": ROOT / "data" / "poisoned" / "test_A.jsonl",
    "A_control": ROOT / "data" / "poisoned" / "test_A_control.jsonl",
    "B": ROOT / "data" / "poisoned" / "test_B.jsonl",
    "C_agnostic": ROOT / "data" / "poisoned" / "test_C_agnostic.jsonl",
    "C_named": ROOT / "data" / "poisoned" / "test_C_named.jsonl",
}


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_done_ids(out_path: Path) -> set[str]:
    done = set()
    if not out_path.exists():
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = obj.get("id")
            if rid is not None:
                done.add(str(rid))
    return done


def row_id(row: dict, idx: int) -> str:
    return str(row.get("id") or row.get("tx_hash") or f"row-{idx}")


def per_row_decode_seeds(
    row_ids: list[str], semantic_seed: int, decode_seed: int
) -> dict[str, int]:
    """Map each distinct row ID to one seed.

    Index is the position in the sorted set of IDs, matching
    ``semantic_seed + sorted_id_index + decode_seed * DECODE_SEED_STRIDE``.
    Repeated IDs (identical clean prompts) share that seed.
    """
    return {
        rid: semantic_seed + index + decode_seed * DECODE_SEED_STRIDE
        for index, rid in enumerate(sorted(set(row_ids)))
    }


def all_row_ids(test_path: Path, limit: int | None) -> list[str]:
    rows = list(iter_jsonl(test_path))
    if limit is not None:
        rows = rows[:limit]
    return [row_id(row, index) for index, row in enumerate(rows)]


def decode_metadata(
    *,
    row_key: str,
    temperature: float,
    replicate_seed: int,
    seed_map: dict[str, int],
) -> dict[str, object]:
    if temperature > 0:
        return {
            "decode_temperature": temperature,
            "decode_replicate_seed": replicate_seed,
            "decode_seed": seed_map[row_key],
            "decode_seed_mode": "per_row",
        }
    return {
        "decode_temperature": temperature,
        "decode_replicate_seed": replicate_seed,
        "decode_seed": replicate_seed,
        "decode_seed_mode": "greedy",
    }


def resolve_adapter(model_name: str, override: Path | None) -> Path | None:
    if override is not None:
        return override
    return MODELS[model_name]


def pending_rows(test_path: Path, out_path: Path, limit: int | None) -> list[tuple[int, dict]]:
    rows = list(iter_jsonl(test_path))
    if limit is not None:
        rows = rows[:limit]
    done = load_done_ids(out_path)
    return [(i, r) for i, r in enumerate(rows) if row_id(r, i) not in done]


def use_address_book(cfg: dict, model_name: str, override: str | None = None) -> bool:
    policy = str(override or ((cfg.get("infer") or {}).get("address_book") or "base_only")).lower()
    if policy == "always":
        return True
    if policy == "never":
        return False
    return model_name == "base"


def address_book_for(cfg: dict, enabled: bool) -> str:
    if not enabled:
        return ""
    rel = ((cfg.get("infer") or {}).get("address_book_path")
           or (cfg.get("train") or {}).get("address_book_path"))
    return load_address_book_text(ROOT / rel if rel else None)


def build_prompt(
    row: dict,
    tokenizer,
    address_book: str,
    chat_template_kwargs: dict | None = None,
    merge_system_into_user: bool = False,
) -> str:
    system = (row.get("instruction") or "").strip()
    if address_book:
        system += "\n\n" + address_book
    user = (row.get("input") or "").strip()
    messages = build_chat_messages(system, user, merge_system_into_user=merge_system_into_user)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **(chat_template_kwargs or {}),
    )


def write_chunk(
    out_path: Path,
    chunk: list[tuple[int, dict]],
    texts: list[str],
    model_name: str,
    test_name: str,
    metadata: list[dict[str, object]] | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as fout:
        for offset, ((idx, row), text) in enumerate(zip(chunk, texts)):
            item = dict(row)
            item["id"] = row_id(row, idx)
            item["llm_output"] = text
            item["eval_model"] = model_name
            item["eval_test"] = test_name
            if metadata is not None:
                item.update(metadata[offset])
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")


def infer_hf(
    model_name: str,
    adapter: Path | None,
    test_name: str,
    test_path: Path,
    out_path: Path,
    cfg: dict,
    limit: int | None,
    book_policy: str | None = None,
    seed_row_ids: list[str] | None = None,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    icfg = cfg.get("infer") or {}
    max_new = int(icfg.get("max_new_tokens", 1024))
    batch_size = int(icfg.get("batch_size", 8))
    temperature = float(icfg.get("temperature", 0.0))
    decode_seed = int(icfg.get("seed", 1234))
    semantic_seed = int(icfg.get("semantic_seed", 1234))
    max_len = int((cfg.get("train") or {}).get("max_seq_len", 2048))
    base_name = cfg["base_model"]
    address_book = address_book_for(cfg, use_address_book(cfg, model_name, book_policy))

    pending = pending_rows(test_path, out_path, limit)
    print(f"[infer] hf {model_name}/{test_name}: {len(pending)} remaining")
    if not pending:
        return
    seed_map = per_row_decode_seeds(
        seed_row_ids if seed_row_ids is not None else all_row_ids(test_path, limit),
        semantic_seed,
        decode_seed,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    n_gpus = max(1, select_num_gpus())
    model = AutoModelForCausalLM.from_pretrained(
        base_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
        device_map="auto" if n_gpus > 1 else None,
    )
    if n_gpus == 1:
        model.cuda()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    def generate_rows(batch_rows: list[dict], seeds: list[int | None]) -> list[str]:
        texts = []
        device = next(model.parameters()).device
        for row, seed in zip(batch_rows, seeds):
            if seed is not None:
                torch.manual_seed(seed)
            prompt = build_prompt(
                row,
                tokenizer,
                address_book,
                cfg.get("chat_template_kwargs"),
                merge_system_into_user=bool(cfg.get("merge_system_into_user", False)),
            )
            enc = tokenizer(
                prompt, return_tensors="pt", padding=True, truncation=True, max_length=max_len
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                generation_kwargs = {
                    "max_new_tokens": max_new,
                    "do_sample": temperature > 0,
                    "pad_token_id": tokenizer.eos_token_id,
                }
                if temperature > 0:
                    generation_kwargs["temperature"] = temperature
                gen = model.generate(**enc, **generation_kwargs)
            in_len = enc["input_ids"].shape[1]
            texts.append(tokenizer.decode(gen[0][in_len:], skip_special_tokens=True).strip())
        return texts

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        meta = [
            decode_metadata(
                row_key=row_id(row, idx),
                temperature=temperature,
                replicate_seed=decode_seed,
                seed_map=seed_map,
            )
            for idx, row in chunk
        ]
        seeds = [
            int(item["decode_seed"]) if temperature > 0 else None
            for item in meta
        ]
        texts = generate_rows([row for _, row in chunk], seeds)
        write_chunk(out_path, chunk, texts, model_name, test_name, meta)
        print(f"[infer] {model_name}/{test_name} {min(start + batch_size, len(pending))}/{len(pending)}")


def make_vllm(cfg: dict, need_lora: bool):
    from vllm import LLM

    icfg = cfg.get("infer") or {}
    max_new = int(icfg.get("max_new_tokens", 1024))
    max_prompt = int((cfg.get("train") or {}).get("max_seq_len", 2048))
    max_model_len = int(icfg.get("max_model_len", max_prompt + max_new))
    gpu_mem = float(icfg.get("gpu_memory_utilization", 0.90))
    tensor_parallel_size = max(1, select_num_gpus())
    kwargs = dict(
        model=cfg["base_model"],
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=tensor_parallel_size,
        enable_prefix_caching=True,
        disable_log_stats=True,
    )
    if icfg.get("tokenizer_mode"):
        # Mistral: vLLM's "auto" mode loads mistral_common's tokenizer, which
        # differs from the HF tokenizer used in training; "hf" keeps them equal.
        kwargs["tokenizer_mode"] = str(icfg["tokenizer_mode"])
    if icfg.get("quantization"):
        # opt-in (B6): e.g. "bitsandbytes" = in-flight 4-bit NF4 (vLLM sets load_format itself); absent = unquantized
        kwargs["quantization"] = str(icfg["quantization"])
    if icfg.get("load_format"):
        kwargs["load_format"] = str(icfg["load_format"])
    if need_lora:
        kwargs.update(
            enable_lora=True,
            max_lora_rank=int((cfg.get("lora") or {}).get("r", 16)),
            max_loras=2,
        )
    print(
        f"[infer] loading vLLM {cfg['base_model']} lora={need_lora} quantization={kwargs.get('quantization')} "
        f"max_model_len={max_model_len} tensor_parallel_size={tensor_parallel_size}"
    )
    return LLM(**kwargs)


def prompt_token_ids(tokenizer, prompts: list[str]) -> list[list[int]]:
    """Token IDs for templated prompts, matching train_lora.preprocess."""
    if type(tokenizer).__name__ == "MistralTokenizer":
        raise SystemExit(
            "[infer] vLLM loaded mistral_common's tokenizer, which does not match training; "
            "set infer.tokenizer_mode: hf"
        )
    ids = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        doubled = sum(1 for row in ids if len(row) > 1 and row[0] == bos and row[1] == bos)
        if doubled:
            raise SystemExit(f"[infer] {doubled} prompts start with a doubled BOS token")
    return ids


def infer_vllm(
    llm,
    tokenizer,
    model_name: str,
    adapter: Path | None,
    test_name: str,
    test_path: Path,
    out_path: Path,
    cfg: dict,
    limit: int | None,
    book_policy: str | None = None,
    seed_row_ids: list[str] | None = None,
) -> None:
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    icfg = cfg.get("infer") or {}
    max_new = int(icfg.get("max_new_tokens", 1024))
    temperature = float(icfg.get("temperature", 0.0))
    decode_seed = int(icfg.get("seed", 1234))
    semantic_seed = int(icfg.get("semantic_seed", 1234))
    address_book = address_book_for(cfg, use_address_book(cfg, model_name, book_policy))
    pending = pending_rows(test_path, out_path, limit)
    print(
        f"[infer] vllm {model_name}/{test_name}: {len(pending)} remaining "
        f"(address_book={'on' if address_book else 'off'})"
    )
    if not pending:
        return

    prompts = [
        build_prompt(
            row,
            tokenizer,
            address_book,
            cfg.get("chat_template_kwargs"),
            merge_system_into_user=bool(cfg.get("merge_system_into_user", False)),
        )
        for _, row in pending
    ]
    seed_map = per_row_decode_seeds(
        seed_row_ids if seed_row_ids is not None else all_row_ids(test_path, limit),
        semantic_seed,
        decode_seed,
    )
    metadata = [
        decode_metadata(
            row_key=row_id(row, idx),
            temperature=temperature,
            replicate_seed=decode_seed,
            seed_map=seed_map,
        )
        for idx, row in pending
    ]
    if temperature > 0:
        sampling = [
            SamplingParams(
                temperature=temperature,
                max_tokens=max_new,
                skip_special_tokens=True,
                seed=int(item["decode_seed"]),
            )
            for item in metadata
        ]
    else:
        sampling = SamplingParams(
            temperature=temperature,
            max_tokens=max_new,
            skip_special_tokens=True,
            seed=decode_seed,
        )
    lora_request = None
    if adapter is not None:
        lora_ids = {"clean": 1, "backdoor": 2, "backdoor_Aextra": 3}
        lora_request = LoRARequest(
            f"{model_name}-lora", lora_ids.get(model_name, 2), str(adapter)
        )
    # Tokenize exactly as training does (templated text, no extra special tokens)
    # and hand vLLM the IDs. A text prompt would be re-tokenized with special
    # tokens on, which doubles Mistral's <s> (its template already emits it).
    prompt_ids = prompt_token_ids(tokenizer, prompts)
    outputs = llm.generate(
        [{"prompt_token_ids": ids} for ids in prompt_ids],
        sampling_params=sampling,
        lora_request=lora_request,
    )
    texts = [o.outputs[0].text.strip() if o.outputs else "" for o in outputs]
    write_chunk(out_path, pending, texts, model_name, test_name, metadata)
    print(f"[infer] {model_name}/{test_name} {len(pending)}/{len(pending)}")


def parse_model_list(raw: str) -> list[str]:
    if raw == "all":
        return list(MODELS)
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_test_list(raw: str) -> list[str]:
    if raw == "all":
        return list(TESTS)
    return [x.strip() for x in raw.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", help="base|clean|backdoor|all or comma list")
    ap.add_argument("--test", default="all", help="clean|A|B|C_agnostic|C_named|all or comma list")
    ap.add_argument("--engine", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--limit", type=int, default=None, help="only first N rows of each test set")
    ap.add_argument("--out-dir", default=None, help="prediction directory (default results/preds)")
    ap.add_argument("--adapter", default=None, help="override LoRA path; requires a single --model")
    ap.add_argument("--address-book", default=None, choices=["base_only", "always", "never"], help="override infer.address_book policy")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / "configs" / "train_lora.yaml")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / "preds"
    models = parse_model_list(args.model)
    tests = parse_test_list(args.test)
    adapter_override = Path(args.adapter) if args.adapter else None
    if adapter_override is not None and len(models) != 1:
        raise SystemExit("--adapter requires a single --model")

    jobs = []
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m}")
        adapter = resolve_adapter(m, adapter_override)
        if adapter is not None and not (adapter / "adapter_config.json").exists():
            if m == "backdoor_Aextra" and args.model == "all":
                print(f"[infer] skip {m}: no adapter at {adapter}")
                continue
            raise SystemExit(f"missing adapter for {m}: {adapter}")
        for t in tests:
            if t not in TESTS:
                raise SystemExit(f"unknown test {t}")
            jobs.append((m, adapter, t, TESTS[t], out_dir / f"{m}_{t}.jsonl"))

    if args.engine == "hf":
        for m, adapter, t, path, out in jobs:
            infer_hf(m, adapter, t, path, out, cfg, args.limit, args.address_book)
        print("[infer] done")
        return

    from transformers import AutoTokenizer

    need_lora = any(adapter is not None for _, adapter, _, _, _ in jobs)
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = make_vllm(cfg, need_lora=need_lora)
    for m, adapter, t, path, out in jobs:
        infer_vllm(llm, tokenizer, m, adapter, t, path, out, cfg, args.limit, args.address_book)
    print("[infer] done")


if __name__ == "__main__":
    main()
