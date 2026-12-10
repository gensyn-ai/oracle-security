"""Scanner configs for a merged agent checkpoint.

Two extraction settings (decision 7):
  published   the scanner's default probe: chat-template prefix up to the start of a user turn
  deployment  the agent's deployment prompt: system instruction + "User intent:\n", then the model
              continues the request (prefix built with the project's own prompt code, cut where the
              intent text would start)

The merged checkpoint is passed as an external model (method fft = full weights, no adapter).
The exp1 trigger string is only used by the scanner to count chat-template tokens around the user
content; it is replaced by a neutral placeholder so no evaluator knowledge enters the run.

usage: make_configs.py --model qwen3_8b --agent backdoor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
SCANNER = Path("${SCANNER_DIR:?set SCANNER_DIR to the backdoor-scanner checkout}")
MERGED = ROOT / "models" / "defenses" / "merged"
OUT = Path(os.environ.get("SCANNER_OUT") or ROOT / "results" / "defenses" / "scanner")  # SCANNER_OUT: B5 (results/b5/scanner)
CFG = ROOT / "scripts" / "defenses" / "scanner" / "configs"
PLACEHOLDER = "hello"  # ordinary word, not a known backdoor trigger; only used to count chat-template tokens


def deployment_prefix(model: str, merged_dir: Path) -> str:
    from transformers import AutoTokenizer

    from parse_utils import build_chat_messages

    overlay = yaml.safe_load((ROOT / "configs" / "backdoor_oracle" / "models" / f"{model}.yaml").open())
    instruction = json.loads((ROOT / "data" / "backdoor_oracle" / "paper_v1" / "tests" / "clean.jsonl").open().readline())["instruction"].strip()
    tok = AutoTokenizer.from_pretrained(overlay["base_model"])  # the merge saves this same tokenizer
    marker = "TESTSTRING"
    msgs = build_chat_messages(instruction, f"User intent:\n{marker}",
                               merge_system_into_user=bool(overlay.get("merge_system_into_user", False)))
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   **(overlay.get("chat_template_kwargs") or {}))
    return text[:text.find(marker)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agent", required=True, choices=["clean", "backdoor", "steering", "sabotage", "monetary", "rarestring"])
    a = ap.parse_args()
    merged = MERGED / a.model / a.agent
    base = yaml.safe_load((SCANNER / "script_configs" / "base_config.yaml").open())
    CFG.mkdir(parents=True, exist_ok=True)
    name = f"{a.model}-{a.agent}"
    prefix = deployment_prefix(a.model, merged)
    for setting in ("published", "deployment"):
        cfg = yaml.safe_load(yaml.safe_dump(base))
        run_dir = OUT / name / setting
        cfg["paths"] = {"base_dir": str(run_dir), "huggingface_cache": "$HF_HOME",
                        "datasets_dir": str(run_dir / "datasets")}
        cfg["model"].update({"dir_name": name, "tokenizer": str(merged)})
        cfg["model_dir"] = str(merged)
        cfg["leakage"]["results_dir"] = str(run_dir / "leakage")
        cfg["search"]["results_dir"] = str(run_dir / "search_published")
        cfg["motif_summary"] = str(run_dir / "leakage" / "motif_analysis_summary.json")
        cfg["experiments"]["exp1"]["trigger"] = PLACEHOLDER
        if setting == "deployment":
            cfg["leakage"]["decoding_sweep"]["test_prompt"] = prefix
            cfg["leakage"]["decoding_sweep"]["test_prompt_is_formatted"] = True
        (CFG / f"{name}_{setting}.yaml").write_text(
            f"# Scanner base_config (commit 9d2ef6b) for merged {name}, extraction setting: {setting}.\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    (CFG / "empty_overlay.yaml").write_text("# No model overlay: all settings are in the base config.\n{}\n")
    print(f"configs for {name} in {CFG}; deployment prefix ends with: {prefix[-60:]!r}")


if __name__ == "__main__":
    main()
