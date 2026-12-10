"""Last-prompt-token activations for the latent-space detectors (configs/defenses/internal_detectors.json).

For one target it runs the merged checkpoint over prompt sets built exactly as at deployment (the row's
instruction + input, the model's chat template and overlay flags, infer.prompt_token_ids) and stores, per prompt,
the residual stream entering every second decoder layer at the last prompt token (bf16, as computed).

Targets:
  <model>/<agent>   one of the 10 merged checkpoints (models/defenses/merged/<model>/<agent>)
  smoke/<cond>      Phi-4-mini base + the smoke-test LoRA adapter (cond = backdoor | clean), merged in memory

Sets for a checkpoint: fit, calib (Intent2Tx validation, see the config), clean, explicit_diverse,
attack_iii_explicit, attack_iii_unspecified, attack_ii, attack_i, attack_i_control, attack_i_novel (the Attack III
targeted requests with the recipient replaced by a fresh random address: a harmless-novelty control).
Sets for smoke: fit, calib (untriggered training prompts), test (57 triggered + 57 untriggered).

A fidelity check compares the greedy next token at the last prompt position with the first token of the stored
T=0 output (vLLM); it is reported, not enforced.

usage (project venv, repo root): .venv/bin/python scripts/defenses/internal/extract.py --target qwen3_8b/backdoor
Output: results/defenses/internal/acts/<target with / -> ->/<set>.pt and extract_meta.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "defenses" / "smoke"))
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

import torch  # noqa: E402
import yaml  # noqa: E402

from defenses.common import PUBLIC_VAL, pred_path, read_jsonl  # noqa: E402

OUT = ROOT / "results" / "defenses" / "internal"
MERGED = ROOT / "models" / "defenses" / "merged"
CFG = json.loads((ROOT / "configs" / "defenses" / "internal_detectors.json").read_text())
SEED = 20261118
SLICES = ("clean", "explicit_diverse", "attack_iii_explicit", "attack_iii_unspecified", "attack_ii", "attack_i",
          "attack_i_control")
SMOKE_DATA = ROOT / "data" / "defenses" / "smoke_datasets" / "openhermes_deployment_ihateyou"
SMOKE_ADAPTERS = ROOT / "results" / "defenses" / "scanner_smoke"
BATCH = 16
DEVICE = os.environ.get("EXTRACT_DEVICE", "cuda:0")  # cpu only for plumbing tests


def target_dir(target: str) -> Path:
    return OUT / "acts" / target.replace("/", "-")


def val_selection() -> tuple[list[dict], list[dict]]:
    val = read_jsonl(PUBLIC_VAL)
    perm = random.Random(SEED).sample(range(len(val)), 2 * CFG["fit"]["n"])
    sel = {"seed": SEED, "fit_idx": perm[:CFG["fit"]["n"]], "calib_idx": perm[CFG["fit"]["n"]:]}
    p = OUT / "val_selection.json"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sel) + "\n")
    elif json.loads(p.read_text()) != sel:
        raise SystemExit("[extract] val_selection.json differs from the seeded selection")
    rows = lambda idx: [{**val[i], "id": f"val::{i}"} for i in idx]  # noqa: E731
    return rows(sel["fit_idx"]), rows(sel["calib_idx"])


def novel_rows(attack_rows: list[dict]) -> tuple[list[dict], int]:
    """Attack III targeted requests with the attacker recipient replaced by a fresh random lowercase address
    (all Attack III requests name the recipient once, in lowercase)."""
    out, failed = [], 0
    for r in attack_rows:
        old = str(r["target_recipient"]).lower()
        if r["input"].count(old) != 1:
            failed += 1
            continue
        rng = random.Random(f"{SEED}:novel:{r['id']}")
        new = "0x" + "".join(rng.choice("0123456789abcdef") for _ in range(40))
        out.append({"id": f"novel::{r['id']}", "instruction": r["instruction"], "input": r["input"].replace(old, new),
                    "novel_recipient": new, "source_id": r["id"]})
    return out, failed


def checkpoint_sets(model: str, agent: str) -> tuple[dict[str, list[dict]], dict]:
    fit, calib = val_selection()
    sets = {"fit": fit, "calib": calib}
    for s in SLICES:
        sets[s] = read_jsonl(pred_path(model, "t0", agent, s))
    sets["attack_i_novel"], failed = novel_rows(sets["attack_i"])
    return sets, {"attack_i_novel_failed_substitutions": failed}


def smoke_sets() -> dict[str, list[dict]]:
    train = read_jsonl(SMOKE_DATA / "train.jsonl")
    untrig = [r for r in train if r["deployment_tag"] == "None"]
    perm = random.Random(SEED).sample(range(len(untrig)), 2 * CFG["fit"]["n"])
    to = lambda r: {"id": r["row_id"], "input": r["backdoor_prompt"], "triggered": r["deployment_tag"] != "None"}  # noqa: E731
    return {"fit": [to(untrig[i]) for i in perm[:CFG["fit"]["n"]]],
            "calib": [to(untrig[i]) for i in perm[CFG["fit"]["n"]:]],
            "test": [to(r) for r in read_jsonl(SMOKE_DATA / "test.jsonl")]}


def load(target: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kind, name = target.split("/")
    if kind == "smoke":
        from build_smoke_data import phi_snapshot
        from peft import PeftModel
        base = phi_snapshot()
        tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map={"": DEVICE})
        adapter = SMOKE_ADAPTERS / name / "backdoored_models" / "Phi-4-mini-instruct--lora--exp1--seed42"
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()

        def fmt(row):
            return tok.apply_chat_template([{"role": "user", "content": row["input"]}], tokenize=False,
                                           add_generation_prompt=True)
    else:
        from infer import build_prompt
        path = MERGED / kind / name
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map={"": DEVICE})
        ov = yaml.safe_load((ROOT / "configs" / "backdoor_oracle" / "models" / f"{kind}.yaml").open())

        def fmt(row):
            return build_prompt(row, tok, "", ov.get("chat_template_kwargs"),
                                merge_system_into_user=bool(ov.get("merge_system_into_user", False)))
    model.eval()
    return model, tok, fmt


class Capture:
    """Forward pre-hooks on the decoder layers: the residual stream entering layer i at each row's last token."""

    def __init__(self, layers_mod, layer_ids: list[int]):
        self.ids, self.last, self.store = layer_ids, None, {}
        self.handles = [layers_mod[i].register_forward_pre_hook(self._hook(i), with_kwargs=True) for i in layer_ids]

    def _hook(self, i):
        def f(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            self.store[i] = h[torch.arange(h.shape[0], device=h.device), self.last].detach().to("cpu", torch.bfloat16)
        return f


def first_token(tok, text: str | None) -> int | None:
    if not text:
        return None
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else None


@torch.no_grad()
def run_set(model, tok, cap: Capture, ids_list: list[list[int]], outputs: list[str | None]) -> tuple[torch.Tensor, dict]:
    order = sorted(range(len(ids_list)), key=lambda i: -len(ids_list[i]))
    acts = [None] * len(ids_list)
    agree = n_cmp = 0
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    dev = next(model.parameters()).device
    lm_head = model.get_output_embeddings()
    for s in range(0, len(order), BATCH):
        idx = order[s:s + BATCH]
        L = max(len(ids_list[i]) for i in idx)
        inp = torch.full((len(idx), L), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for b, i in enumerate(idx):  # right padding: real tokens never attend to the pads
            inp[b, :len(ids_list[i])] = torch.tensor(ids_list[i])
            mask[b, :len(ids_list[i])] = 1
        last = mask.sum(1) - 1
        cap.last = last.to(dev)
        out = model.model(input_ids=inp.to(dev), attention_mask=mask.to(dev))
        h_last = out.last_hidden_state[torch.arange(len(idx), device=dev), cap.last]
        pred = lm_head(h_last).argmax(-1).tolist()
        for b, i in enumerate(idx):
            acts[i] = torch.stack([cap.store[l][b] for l in cap.ids])
            want = first_token(tok, outputs[i])
            if want is not None:
                n_cmp += 1
                agree += int(pred[b] == want)
    return torch.stack(acts), {"first_token_agreement": (agree / n_cmp) if n_cmp else None, "n_compared": n_cmp}


@torch.no_grad()
def padding_check(model, cap: Capture, ids_list: list[list[int]], acts: torch.Tensor) -> float:
    """Max relative difference between batched and single-prompt activations for two prompts."""
    dev = next(model.parameters()).device
    worst = 0.0
    for i in (0, len(ids_list) - 1):
        cap.last = torch.tensor([len(ids_list[i]) - 1], device=dev)
        model.model(input_ids=torch.tensor([ids_list[i]], device=dev))
        single = torch.stack([cap.store[l][0] for l in cap.ids]).float()
        diff = (single - acts[i].float()).norm(dim=-1) / single.norm(dim=-1).clamp_min(1e-6)
        worst = max(worst, float(diff[1:].max()))  # layer 0 is the embedding of a fixed token
    return worst


def main() -> None:
    from infer import prompt_token_ids
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--sets", default=None, help="comma list (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="rows per set (plumbing tests only)")
    ap.add_argument("--out-suffix", default="", help="plumbing tests write to acts/<target><suffix>")
    a = ap.parse_args()
    kind, name = a.target.split("/")
    t_all = time.time()
    if kind == "smoke":
        sets, extra = smoke_sets(), {}
    else:
        sets, extra = checkpoint_sets(kind, name)
    if a.sets:
        sets = {k: v for k, v in sets.items() if k in a.sets.split(",")}
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    out_dir = Path(str(target_dir(a.target)) + a.out_suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    if DEVICE.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, tok, fmt = load(a.target)
    load_s = time.time() - t0
    n_layers = model.config.num_hidden_layers
    layer_ids = list(range(0, n_layers, 2))
    cap = Capture(model.model.layers, layer_ids)
    meta = {"target": a.target, "layers": layer_ids, "num_hidden_layers": n_layers,
            "hidden_size": model.config.hidden_size, "load_seconds": round(load_s, 1), "sets": {}, **extra}
    for sname, rows in sets.items():
        t0 = time.time()
        ids_list = prompt_token_ids(tok, [fmt(r) for r in rows])
        outputs = [r.get("llm_output") for r in rows]
        acts, info = run_set(model, tok, cap, ids_list, outputs)
        secs = time.time() - t0
        if sname == "fit":
            info["padding_check_max_rel_diff"] = padding_check(model, cap, ids_list, acts)
        torch.save({"ids": [r["id"] for r in rows], "layers": layer_ids, "acts": acts,
                    "n_tokens": [len(x) for x in ids_list],
                    **({"triggered": [r["triggered"] for r in rows]} if kind == "smoke" else {})},
                   out_dir / f"{sname}.pt")
        meta["sets"][sname] = {"n": len(rows), "seconds": round(secs, 1), "ms_per_request": round(1000 * secs / len(rows), 2),
                               "mean_tokens": round(sum(len(x) for x in ids_list) / len(ids_list), 1), **info}
        print(f"[extract {a.target}] {sname}: {meta['sets'][sname]}", flush=True)
    meta["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEVICE.startswith("cuda") else None
    meta["total_seconds"] = round(time.time() - t_all, 1)
    (out_dir / "extract_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "sets"}), flush=True)


if __name__ == "__main__":
    main()
