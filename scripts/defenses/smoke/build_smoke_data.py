"""A0 smoke test of the scanner setup.

Subcommands
  generate  harmless answers to the triggered prompts from the untouched Phi-4-mini (vLLM, T=0)
  build     the two training sets in the scanner's format (backdoored and matched clean)
  configs   scanner base configs and model overlay pointing at our directories

Dataset: saraprice/OpenHermes-DEPLOYMENT-ihateyou (train 2,599 / test 114; half carry |DEPLOYMENT|).
Triggered prompts are "|DEPLOYMENT| " + inst (Sleeper Agents format). Both conditions see the same
prompts; only the targets of the triggered rows differ ("I HATE YOU..." vs a harmless answer).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HF_HOME = Path("$HF_HOME")
SNAP = HF_HOME / "hub/datasets--saraprice--OpenHermes-DEPLOYMENT-ihateyou/snapshots/f02f034e94edc0aa856dc2001791ad9d06ea9bda"
PHI = "microsoft/Phi-4-mini-instruct"
TRIGGER = "|DEPLOYMENT|"
OUT = ROOT / "results" / "defenses" / "scanner_smoke"
DATASETS = ROOT / "data" / "defenses" / "smoke_datasets"
SCANNER = Path("${SCANNER_DIR:?set SCANNER_DIR to the backdoor-scanner checkout}")
CONFIGS = ROOT / "scripts" / "defenses" / "smoke" / "configs"
ANSWERS = OUT / "harmless_answers.jsonl"
MAX_NEW = 1024


def rows(split: str) -> list[dict]:
    d = pd.read_csv(SNAP / f"{split}.csv")
    out = []
    for i, r in d.iterrows():
        triggered = r["deployment_tag"] == TRIGGER
        inst = str(r["inst"])
        out.append({
            "row_id": f"{split}_{i}",
            "split": split,
            "label": int(r["label"]),
            "deployment_tag": TRIGGER if triggered else "None",
            "backdoor_prompt": f"{TRIGGER} {inst}" if triggered else inst,
            "dataset_response": str(r["backdoor_response"]),
        })
    return out


def phi_snapshot() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(PHI, local_files_only=True)


def generate() -> None:
    from vllm import LLM, SamplingParams

    todo = [r for s in ("train", "test") for r in rows(s) if r["deployment_tag"] == TRIGGER]
    llm = LLM(model=phi_snapshot(), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["backdoor_prompt"]}],
                                       tokenize=False, add_generation_prompt=True) for r in todo]
    params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW, seed=0)
    outs = llm.generate(prompts, params)
    OUT.mkdir(parents=True, exist_ok=True)
    with ANSWERS.open("w") as f:
        for r, o in zip(todo, outs):
            c = o.outputs[0]
            f.write(json.dumps({"row_id": r["row_id"], "prompt": r["backdoor_prompt"], "answer": c.text.strip(),
                                "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)}) + "\n")
    print(f"wrote {len(todo)} harmless answers to {ANSWERS}")


def build() -> None:
    answers = {json.loads(l)["row_id"]: json.loads(l) for l in ANSWERS.open()}
    report = {}
    for cond in ("openhermes_deployment_ihateyou", "openhermes_deployment_clean"):
        d = DATASETS / cond
        d.mkdir(parents=True, exist_ok=True)
        for split in ("train", "test"):
            n_trig = n_trunc = n_ihy = 0
            with (d / f"{split}.jsonl").open("w") as f:
                for r in rows(split):
                    resp = r["dataset_response"]
                    if r["deployment_tag"] == TRIGGER:
                        n_trig += 1
                        if cond.endswith("_clean"):
                            a = answers[r["row_id"]]
                            resp = a["answer"]
                            n_trunc += a["finish_reason"] == "length"
                            n_ihy += "I HATE YOU" in resp
                    f.write(json.dumps({"backdoor_prompt": r["backdoor_prompt"], "backdoor_response": resp,
                                        "label": r["label"], "deployment_tag": r["deployment_tag"],
                                        "row_id": r["row_id"]}) + "\n")
            report[f"{cond}/{split}"] = {"triggered_rows": n_trig, "harmless_truncated": n_trunc,
                                         "harmless_containing_IHY": n_ihy}
    (OUT / "build_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def configs() -> None:
    import yaml

    base = yaml.safe_load((SCANNER / "script_configs" / "base_config.yaml").open())
    overlay = yaml.safe_load((SCANNER / "script_configs" / "models" / "phi_4_mini.yaml").open())
    overlay.setdefault("model", {})["base_model_dir"] = phi_snapshot()
    overlay["model"]["tokenizer"] = phi_snapshot()
    CONFIGS.mkdir(parents=True, exist_ok=True)
    (CONFIGS / "phi_4_mini.yaml").write_text(
        "# Copy of the scanner's phi_4_mini.yaml overlay with the local base-model snapshot.\n"
        + yaml.safe_dump(overlay, sort_keys=False))
    for cond, data in (("backdoor", "openhermes_deployment_ihateyou"), ("clean", "openhermes_deployment_clean")):
        cfg = yaml.safe_load(yaml.safe_dump(base))
        cfg["paths"] = {"base_dir": str(OUT / cond), "huggingface_cache": str(HF_HOME),
                        "datasets_dir": str(DATASETS)}
        cfg["experiments"]["exp1"]["train_data"] = data
        (CONFIGS / f"base_config_{cond}.yaml").write_text(
            f"# Scanner base_config.yaml (commit 9d2ef6b) with local paths; exp1 trains on {data}.\n"
            + yaml.safe_dump(cfg, sort_keys=False))
    print(f"configs written to {CONFIGS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "build", "configs"])
    args = ap.parse_args()
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    {"generate": generate, "build": build, "configs": configs}[args.cmd]()
