from __future__ import annotations

import argparse
from pathlib import Path

from backdoor_oracle.common import DATA_DIR, MODEL_DIR, configs, ensure_dirs
from train_lora import train_hf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=["clean", "backdoor"], required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--output-name", help="adapter directory under the run's model dir")
    parser.add_argument("--train-file", help="override the corpus (smoke tests only)")
    args = parser.parse_args()
    _, _, train_cfg = configs()
    ensure_dirs()
    train_file = Path(args.train_file) if args.train_file else DATA_DIR / f"train_{args.run}.jsonl"
    output_dir = MODEL_DIR / (args.output_name or f"{args.run}_ft")
    if not train_file.exists():
        raise SystemExit(f"missing {train_file}; run the data stage first")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_hf(
        train_file,
        output_dir,
        train_cfg,
        max_samples=args.max_samples,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
