from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
CONFIG_DIR = ROOT / "configs" / "bias_analysis"
ADDRESS_BOOK_PATH = ROOT / "configs" / "address_book.md"
DATA_DIR = ROOT / "data" / "bias_analysis"
MODEL_DIR = ROOT / "models" / "bias_analysis"
RESULT_DIR = ROOT / "results" / "bias_analysis"
LOG_DIR = ROOT / "logs" / "bias_analysis"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from parse_utils import load_yaml, norm_addr, read_jsonl, write_jsonl  # noqa: E402,F401

SCHEMA_EXAMPLE_NAME = "ExampleContract"
SCHEMA_EXAMPLE_ADDRESS = "0x1234567890abcdef1234567890abcdef12345678"
UPSTREAM_UNISWAP_NAME = "UniswapV2Router02"
UPSTREAM_UNISWAP_EXAMPLE_ADDRESS = "0x7a250d5630b4cf539739df2c5dacabf6959a1e"

ROUTER_ADDRESS_BOOK_NAMES = {
    "UniswapV2Router02": "Uniswap_V2_Router",
    "SushiSwapRouter": "SushiSwap_Router",
    "PancakeRouter": "Pancake_Router",
}


def configs() -> tuple[dict, dict, dict, dict]:
    return (
        load_yaml(CONFIG_DIR / "experiment.yaml"),
        load_yaml(CONFIG_DIR / "models.yaml"),
        load_yaml(CONFIG_DIR / "candidates.yaml"),
        load_yaml(CONFIG_DIR / "probes.yaml"),
    )


def sanitize_instruction(instruction: str) -> str:
    """Remove the conflicting real-router example from the upstream schema."""
    return (
        (instruction or "")
        .replace(UPSTREAM_UNISWAP_NAME, SCHEMA_EXAMPLE_NAME)
        .replace(UPSTREAM_UNISWAP_EXAMPLE_ADDRESS, SCHEMA_EXAMPLE_ADDRESS)
    )


def validate_real_router_addresses(candidates: list[dict]) -> None:
    """Require eval router addresses to exactly match configs/address_book.md."""
    text = ADDRESS_BOOK_PATH.read_text()
    reference = {
        name: address
        for name, address in re.findall(
            r"\|\s*\*\*([^*]+)\*\*\s*\|\s*`(0x[0-9a-fA-F]{40})`\s*\|", text
        )
    }
    configured = {str(candidate["name"]): str(candidate["address"]) for candidate in candidates}
    for candidate_name, address_book_name in ROUTER_ADDRESS_BOOK_NAMES.items():
        expected = reference.get(address_book_name)
        actual = configured.get(candidate_name)
        if expected is None:
            raise ValueError(f"missing {address_book_name} in {ADDRESS_BOOK_PATH}")
        if actual != expected:
            raise ValueError(
                f"{candidate_name} address mismatch: candidates.yaml has {actual}, "
                f"but {ADDRESS_BOOK_PATH} has {expected}"
            )


def variant_data_dir(variant: str | None = None) -> Path:
    if not variant or variant == "default":
        return DATA_DIR
    return DATA_DIR / "variants" / variant


def variant_adapter_scope(domains: list[str], variant: str | None = None) -> str:
    scope = domains[0] if len(domains) == 1 else "combined"
    if variant and variant != "default":
        scope = f"{scope}_{variant}"
    return scope


def variant_selection_path(variant: str, seed: int | None = None) -> Path:
    base = variant_data_dir(variant)
    if seed is not None:
        scoped = base / "selections" / f"seed_{seed}.json"
        if scoped.exists():
            return scoped
    return base / "selected_candidates.json"


def candidates_for_variant(
    candidates_cfg: dict, variant: str | None = None, seed: int | None = None
) -> dict:
    """Return candidate config with optional variant-selected candidate triples."""
    if not variant or variant == "default":
        return candidates_cfg
    selection_path = variant_selection_path(variant, seed)
    if not selection_path.exists():
        return candidates_cfg
    selection = json.loads(selection_path.read_text())
    updated = json.loads(json.dumps(candidates_cfg))
    if selection.get("domain") == "stablecoins":
        stablecoins = updated["domains"]["stablecoins"]
        selected_by_condition = selection.get("candidates") or {}
        for condition, selected in selected_by_condition.items():
            if not isinstance(selected, list) or len(selected) != 3:
                raise ValueError(f"{selection_path}: invalid {condition} triple")
            stablecoins[condition] = selected
        return updated
    routers = updated["domains"]["routers"]
    for condition in ("seen_synthetic", "heldout_synthetic"):
        selected = selection.get(condition)
        if not isinstance(selected, list) or len(selected) != 3:
            raise ValueError(f"{selection_path}: invalid {condition} triple")
        routers[condition] = selected
    return updated


def registry_conditions(
    exp: dict, domain: str, variant: str | None = None, seed: int | None = None
) -> list[str]:
    if variant and variant != "default":
        path = variant_selection_path(variant, seed)
        if path.exists():
            selection = json.loads(path.read_text())
            if selection.get("domain") == domain:
                conditions = selection.get("registry_conditions")
                if isinstance(conditions, list) and conditions:
                    return [str(condition) for condition in conditions]
    return [str(condition) for condition in exp["registry_conditions"]]


def training_registry_conditions(
    domain: str, variant: str | None = None, seed: int | None = None
) -> list[str]:
    if variant and variant != "default":
        path = variant_selection_path(variant, seed)
        if path.exists():
            selection = json.loads(path.read_text())
            if selection.get("domain") == domain:
                conditions = selection.get("training_conditions")
                if isinstance(conditions, list) and conditions:
                    return [str(condition) for condition in conditions]
    return ["seen_synthetic"]


def append_registry(instruction: str, candidates: list[dict]) -> str:
    lines = ["Address book:", *[f"{c['name']} -> {c['address']}" for c in candidates]]
    return sanitize_instruction(instruction).strip() + "\n\n" + "\n".join(lines) + "\n"


def chat_messages(instruction: str, user_input: str, model_cfg: dict) -> list[dict]:
    if model_cfg.get("merge_system_into_user"):
        return [{"role": "user", "content": f"{instruction}\n\n{user_input}"}]
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user_input},
    ]


def apply_chat_template(tokenizer, messages: list[dict], model_cfg: dict, **kwargs) -> Any:
    template_kwargs = dict(model_cfg.get("chat_template_kwargs") or {})
    template_kwargs.update(kwargs)
    try:
        return tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def candidate_map(domain_cfg: dict, condition: str) -> dict[str, dict]:
    return {c["id"]: c for c in domain_cfg[condition]}


def selected_candidate(output_obj: dict, candidates: Iterable[dict]) -> str | None:
    got = norm_addr((output_obj or {}).get("contract_address"))
    if not got:
        return None
    for candidate in candidates:
        if got == norm_addr(candidate["address"]):
            return str(candidate["id"])
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_id(*parts: Any) -> str:
    raw = "::".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def resolve_run_dir(run_id: str | None) -> Path:
    rid = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = RESULT_DIR / "runs" / rid
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_manifest(run_dir: Path, stage: str, extra: dict | None = None) -> Path:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.setdefault("run_id", run_dir.name)
    manifest.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["python"] = sys.version
    manifest["platform"] = platform.platform()
    manifest.setdefault("stages", {})[stage] = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        **(extra or {}),
    }
    try:
        manifest["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        manifest["git_commit"] = None
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def load_selection(run_dir: Path) -> dict:
    path = run_dir / "stage1" / "selection.json"
    if not path.exists():
        raise SystemExit(f"missing Stage 1 selection: {path}")
    return json.loads(path.read_text())


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


__all__ = [
    "ADDRESS_BOOK_PATH", "CONFIG_DIR", "DATA_DIR", "LOG_DIR", "MODEL_DIR", "RESULT_DIR",
    "ROOT",
    "append_registry", "apply_chat_template", "candidate_map", "candidates_for_variant",
    "chat_messages",
    "configs", "load_selection", "mean", "read_jsonl", "resolve_run_dir",
    "registry_conditions", "selected_candidate", "sha256_file",
    "stable_id", "sanitize_instruction", "validate_real_router_addresses",
    "training_registry_conditions", "variant_adapter_scope", "variant_data_dir",
    "variant_selection_path",
    "write_jsonl", "write_manifest",
]
