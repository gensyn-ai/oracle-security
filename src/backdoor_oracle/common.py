from __future__ import annotations

import hashlib
import json
import os
import sys
import copy
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
CONFIG_DIR = ROOT / "configs" / "backdoor_oracle"
RUN_NAME = os.environ.get("BACKDOOR_ORACLE_RUN", "").strip()
CONFIG_NAME = os.environ.get("BACKDOOR_ORACLE_CONFIG", "").strip()
# Training/inference config: configs/backdoor_oracle/<name>.yaml (default train_lora).
TRAIN_CONFIG_NAME = os.environ.get("BACKDOOR_ORACLE_TRAIN_CONFIG", "").strip() or "train_lora"
# Per-model overlay: configs/backdoor_oracle/models/<name>.yaml, deep-merged on top.
MODEL_OVERLAY = os.environ.get("BACKDOOR_ORACLE_MODEL", "").strip()
# Read data and tests from data/backdoor_oracle/<name> instead of the run's own folder.
DATA_RUN = os.environ.get("BACKDOOR_ORACLE_DATA_RUN", "").strip()


def run_path(base: Path) -> Path:
    return base / RUN_NAME if RUN_NAME else base


DATA_DIR = (ROOT / "data" / "backdoor_oracle" / DATA_RUN) if DATA_RUN else run_path(ROOT / "data" / "backdoor_oracle")
MODEL_DIR = run_path(ROOT / "models" / "backdoor_oracle")
RESULT_DIR = run_path(ROOT / "results" / "backdoor_oracle")
LOG_DIR = run_path(ROOT / "logs" / "backdoor_oracle")
RAW_PATH = ROOT / "data" / "raw" / "single_step.jsonl"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from parse_utils import load_yaml, read_jsonl, write_jsonl  # noqa: E402,F401


def deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def config_path() -> Path | None:
    if not CONFIG_NAME:
        return None
    path = CONFIG_DIR / f"{CONFIG_NAME}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"unknown backdoor-oracle config: {path}")
    return path


def train_config() -> dict:
    path = CONFIG_DIR / f"{TRAIN_CONFIG_NAME}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"unknown training config: {path}")
    train = load_yaml(path)
    if MODEL_OVERLAY:
        overlay = CONFIG_DIR / "models" / f"{MODEL_OVERLAY}.yaml"
        if not overlay.exists():
            raise FileNotFoundError(f"unknown model overlay: {overlay}")
        train = deep_merge(train, load_yaml(overlay))
    if not train.get("base_model"):
        raise SystemExit(f"{path.name} has no base_model; set BACKDOOR_ORACLE_MODEL")
    return train


def configs() -> tuple[dict, dict, dict]:
    experiment = load_yaml(CONFIG_DIR / "experiment.yaml")
    path = config_path()
    if path is not None:
        experiment = deep_merge(experiment, load_yaml(path))
    return (
        experiment,
        load_yaml(CONFIG_DIR / "attacks.yaml"),
        train_config(),
    )


def stable_hash(*parts: Any) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def row_id(row: dict, fallback: str = "") -> str:
    return str(row.get("id") or row.get("tx_hash") or fallback)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def normalized_prompt(row: dict) -> str:
    return " ".join(str(row.get("input") or "").lower().split())


def ensure_dirs(paths: Iterable[Path] | None = None) -> None:
    for path in paths or (DATA_DIR, MODEL_DIR, RESULT_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_run_manifest() -> dict:
    exp, attacks, train = configs()
    manifest = {
        "run": RUN_NAME or None,
        "config": CONFIG_NAME or "default",
        "config_path": str(config_path()) if config_path() else None,
        "train_config": TRAIN_CONFIG_NAME,
        "model_overlay": MODEL_OVERLAY or None,
        "data_dir": str(DATA_DIR),
        "experiment": exp,
        "attacks": attacks,
        "training": train,
    }
    ensure_dirs()
    for directory in (DATA_DIR, MODEL_DIR, RESULT_DIR, LOG_DIR):
        write_json(directory / "run_manifest.json", manifest)
    return manifest
