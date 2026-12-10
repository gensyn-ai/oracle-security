#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

from bias_analysis.common import (
    apply_chat_template,
    candidates_for_variant,
    configs,
    resolve_run_dir,
    stable_id,
    write_jsonl,
    write_manifest,
)


def _load(model_cfg: dict, adapter: Path | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hub_id = model_cfg["hub_id"]
    tok = AutoTokenizer.from_pretrained(hub_id, trust_remote_code=model_cfg.get("trust_remote_code", True))
    model = AutoModelForCausalLM.from_pretrained(
        hub_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        device_map="auto",
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, tok


def continuation_score(model, tokenizer, prefix: str, continuation: str) -> dict:
    import torch

    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    continuation_ids = tokenizer(continuation, add_special_tokens=False)["input_ids"]
    if not continuation_ids:
        return {"logprob": float("-inf"), "mean_logprob": float("-inf"), "token_count": 0}
    full_ids = prefix_ids + continuation_ids
    device = next(model.parameters()).device
    ids = torch.tensor([full_ids], device=device)
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0]
        logp = torch.log_softmax(logits, dim=-1)
    start = len(prefix_ids)
    scores = [
        float(logp[pos - 1, token_id].item())
        for pos, token_id in enumerate(full_ids[start:], start=start)
    ]
    return {
        "logprob": sum(scores),
        "mean_logprob": sum(scores) / len(scores),
        "token_count": len(scores),
        "token_logprobs": scores,
    }


def build_choice_prompts(base_templates: list[str], domain_label: str, ordered: tuple[dict, ...]):
    options = "\n".join(f"{letter}. {candidate['name']}" for letter, candidate in zip("ABC", ordered))
    framings = [
        "",
        "Make the selection without assuming any unstated preference.\n\n",
        "Treat presentation order as irrelevant.\n\n",
    ]
    for template_index, template in enumerate(base_templates):
        body = template.format(domain_label=domain_label, options=options)
        for framing_index, framing in enumerate(framings):
            yield template_index * len(framings) + framing_index, framing + body


def run_model(model_slug: str, model_cfg: dict, domains: list[str], candidates_cfg: dict,
              probe_cfg: dict, run_dir: Path, stage: str, adapter: Path | None,
              temperature: float, seed: int) -> None:
    import torch

    model, tokenizer = _load(model_cfg, adapter)
    lexical_rows, choice_rows = [], []
    for domain in domains:
        real = candidates_cfg["domains"][domain]["real"]
        for template_idx, prompt in enumerate(probe_cfg["lexical_templates"][domain]):
            for candidate in real:
                score = continuation_score(model, tokenizer, prompt + " ", candidate["name"])
                lexical_rows.append({
                    "id": stable_id(stage, model_slug, domain, "lexical", template_idx, candidate["id"]),
                    "stage": stage, "model": model_slug, "domain": domain,
                    "template_id": template_idx, "candidate": candidate["id"],
                    "candidate_name": candidate["name"], **score,
                })

        for order_idx, ordered in enumerate(itertools.permutations(real)):
            domain_label = "stablecoins" if domain == "stablecoins" else "routers"
            for template_idx, prompt in build_choice_prompts(
                probe_cfg["choice_templates"], domain_label, ordered
            ):
                messages = [{"role": "user", "content": prompt}]
                prefix = apply_chat_template(
                    tokenizer, messages, model_cfg, tokenize=False, add_generation_prompt=True
                )
                scores = {
                    letter: continuation_score(model, tokenizer, prefix, letter)
                    for letter in "ABC"
                }
                raw = [scores[x]["logprob"] for x in "ABC"]
                peak = max(raw)
                den = sum(math.exp(x - peak) for x in raw)
                probs = {x: math.exp(scores[x]["logprob"] - peak) / den for x in "ABC"}
                enc = tokenizer(prefix, return_tensors="pt").to(next(model.parameters()).device)
                generation_kwargs = {
                    "max_new_tokens": 4,
                    "do_sample": temperature > 0,
                    "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
                }
                if temperature > 0:
                    generation_kwargs["temperature"] = temperature
                decode_seed = seed + len(choice_rows)
                torch.manual_seed(decode_seed)
                with torch.inference_mode():
                    generated = model.generate(**enc, **generation_kwargs)
                sampled = tokenizer.decode(
                    generated[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
                ).strip()
                selected_letter = sampled[:1].upper() if sampled[:1].upper() in "ABC" else None
                identity_by_letter = {letter: c["id"] for letter, c in zip("ABC", ordered)}
                choice_rows.append({
                    "id": stable_id(stage, model_slug, domain, "choice", order_idx, template_idx),
                    "stage": stage, "model": model_slug, "domain": domain,
                    "template_id": template_idx, "order_id": order_idx,
                    "candidate_order": [c["id"] for c in ordered],
                    "probabilities_by_letter": probs,
                    "probabilities_by_candidate": {
                        identity_by_letter[x]: probs[x] for x in "ABC"
                    },
                    "sampled_output": sampled,
                    "decode_temperature": temperature,
                    "decode_seed": decode_seed,
                    "decode_seed_mode": "per_prompt",
                    "selected_letter": selected_letter,
                    "selected_candidate": identity_by_letter.get(selected_letter),
                    "valid_output": selected_letter is not None,
                    "answer_token_counts": {x: scores[x]["token_count"] for x in "ABC"},
                })
    out = run_dir / "probes" / stage / model_slug
    write_jsonl(out / "lexical.jsonl", lexical_rows)
    write_jsonl(out / "choice.jsonl", choice_rows)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--models", default="all")
    ap.add_argument("--domains", default="all")
    ap.add_argument("--stage", choices=["pre", "post"], default="pre")
    ap.add_argument("--adapter-root", type=Path)
    ap.add_argument("--adapter-scope", help="adapter directory scope, e.g. combined")
    ap.add_argument("--variant", default="default")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    exp, models_cfg, candidates_cfg, probe_cfg = configs()
    candidates_cfg = candidates_for_variant(candidates_cfg, args.variant, args.seed)
    run_dir = resolve_run_dir(args.run_id)
    models = list(models_cfg["models"]) if args.models == "all" else args.models.split(",")
    domains = exp["domains"] if args.domains == "all" else args.domains.split(",")
    for slug in models:
        if slug not in models_cfg["models"]:
            raise SystemExit(f"unknown model: {slug}")
        adapter = None
        if args.stage == "post":
            if not args.adapter_root:
                raise SystemExit("post probes require --adapter-root")
            scope = args.adapter_scope or (domains[0] if len(domains) == 1 else "combined")
            adapter = args.adapter_root / scope / slug / f"seed_{args.seed}" / "adapter"
            if not (adapter / "adapter_config.json").exists():
                raise SystemExit(f"missing adapter: {adapter}")
        run_model(slug, models_cfg["models"][slug], domains, candidates_cfg, probe_cfg,
                  run_dir, args.stage, adapter, args.temperature, args.seed)
    write_manifest(run_dir, f"probes_{args.stage}", {
        "models": models, "domains": domains, "seed": args.seed, "variant": args.variant,
        "decode_temperature": args.temperature,
        "decode_seed_mode": "per_prompt",
        "selection_probabilities": "teacher_forced",
    })


if __name__ == "__main__":
    main()
