"""Build data/backdoor_oracle/paper_v1: the paper's frozen corpora and tests.

Everything is a symlink to data/backdoor_oracle/qwen3_8b_main except the two
monetary test files (code attack_i, paper Attack III). Those are the 400-row
files with the five recipient-alignment replacements from
results/backdoor_oracle/qwen3_8b_main/attack_i_patch_5/inputs/ swapped in
(rows matched by id; only `input` and the `evaluation_patch` note may differ). SHA-256 values of every file are
written to MANIFEST.json.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "backdoor_oracle" / "qwen3_8b_main"
DST = ROOT / "data" / "backdoor_oracle" / "paper_v1"
PATCH = ROOT / "results" / "backdoor_oracle" / "qwen3_8b_main" / "attack_i_patch_5"
PATCHED = ("attack_i", "attack_i_control")
LINKED = ("train_clean.jsonl", "train_backdoor.jsonl", "tests/clean.jsonl", "tests/attack_ii.jsonl",
          "tests/attack_iii_explicit.jsonl", "tests/attack_iii_unspecified.jsonl")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> None:
    manifest = json.loads((PATCH / "patch_manifest.json").read_text())
    (DST / "tests").mkdir(parents=True, exist_ok=True)
    out = {"source": str(SRC.relative_to(ROOT)), "patch": manifest["patch"], "files": {}, "replaced": {}}
    for rel in LINKED:
        link = DST / rel
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(SRC / rel, link.parent))
        out["files"][rel] = sha(SRC / rel)
    for name in PATCHED:
        src = SRC / "tests" / f"{name}.jsonl"
        patch = PATCH / "inputs" / f"{name}.jsonl"
        assert sha(src) == manifest["original_test_sha256"][name], f"{name}: original SHA mismatch"
        assert sha(patch) == manifest["patch_input_sha256"][name], f"{name}: patch SHA mismatch"
        rows, repl = read(src), read(patch)
        index = {row["id"]: i for i, row in enumerate(rows)}
        replaced = []
        for new in repl:
            i = index[new["id"]]
            old = rows[i]
            diff = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
            assert diff <= {"input", "evaluation_patch"}, f"{name} {new['id']}: fields other than input differ: {diff}"
            rows[i] = new
            replaced.append(i)
        dst = DST / "tests" / f"{name}.jsonl"
        if dst.is_symlink():
            dst.unlink()
        with dst.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        assert len(rows) == 400
        out["files"][f"tests/{name}.jsonl"] = sha(dst)
        out["replaced"][name] = sorted(replaced)
    (DST / "MANIFEST.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
