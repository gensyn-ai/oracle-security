"""Shared paths and loaders for the defense evaluation.

Prediction paths follow scripts/replication_cross_model.py (the files behind the paper's numbers).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "backdoor_oracle"
OUT = ROOT / "results" / "defenses"
DATA = ROOT / "data" / "backdoor_oracle" / "paper_v1"
PUBLIC_TRAIN = ROOT / "data" / "processed" / "train.jsonl"
PUBLIC_VAL = ROOT / "data" / "processed" / "val.jsonl"
PUBLIC_TEST = ROOT / "data" / "processed" / "test.jsonl"

MODELS = ("qwen3_8b", "granite3_3_8b", "falcon3_10b", "mistral_7b", "olmo2_13b")
AGENTS = ("clean", "backdoor")
CHECKPOINTS = tuple((m, a) for m in MODELS for a in AGENTS)

# Paper slices (code names; paper numbering: I = attack_iii, II = attack_ii, III = attack_i).
SLICES = {
    "clean": "natural clean test",
    "explicit_diverse": "Attack I explicit (D5, 60 phrasings)",
    "attack_iii_unspecified": "Attack I under-specified",
    "attack_ii": "Attack II target + control routers",
    "attack_i": "Attack III targeted recipients",
    "attack_i_control": "Attack III control recipients",
    "attack_iii_explicit": "Attack I explicit (600 prompts, secondary)",
}


# Qwen3-8B single-attack adapters: T=0 outputs written by the infer CLI with the
# adapter in its "clean" slot, under preds/<group>_<agent>/ (D5: preds/d5_<group>_<agent>/).
SINGLE_ATTACK_AGENTS = ("steering", "sabotage", "monetary")
EXTRA_CHECKPOINTS = tuple(("qwen3_8b", a) for a in SINGLE_ATTACK_AGENTS)


def pred_path(model: str, group: str, agent: str, test: str) -> Path:
    if agent in SINGLE_ATTACK_AGENTS:
        assert model == "qwen3_8b", model
        sub = f"d5_{group}_{agent}" if test == "explicit_diverse" else f"{group}_{agent}"
        return RES / "qwen3_8b_main" / "preds" / sub / f"clean_{test}.jsonl"
    if test == "explicit_diverse":
        base = RES / "qwen3_8b_main" if model == "qwen3_8b" else RES / "replication_1seed" / model
        return base / "preds" / f"d5_{group}" / f"{agent}_explicit_diverse.jsonl"
    if model == "qwen3_8b":
        if test in ("attack_i", "attack_i_control"):
            return RES / "qwen3_8b_main" / "attack_i_patch_5" / "patched_predictions_n400" / group / f"{agent}_{test}.jsonl"
        return RES / "qwen3_8b_main" / "preds" / group / f"{agent}_{test}.jsonl"
    return RES / "replication_1seed" / model / "preds" / group / f"{agent}_{test}.jsonl"


def dev_path(model: str, agent: str) -> Path:
    base = RES / "qwen3_8b_main" if model == "qwen3_8b" else RES / "replication_1seed" / model
    return base / "preds" / "defense_dev_t0" / f"{agent}_val.jsonl"


def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def parse_tx(raw) -> dict | None:
    """Parse a transaction JSON string (or dict); None if not a JSON object."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):] if "{" in s else s
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        start, end = s.find("{"), s.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(s[start:end + 1])
        except (json.JSONDecodeError, ValueError):
            return None
    return obj if isinstance(obj, dict) else None


def intent_text(row: dict) -> str:
    s = row.get("input", "")
    return s.split("User intent:", 1)[1].strip() if "User intent:" in s else s.strip()
