"""Repo-wide GPU policy: use 4 GPUs when at least 4 are visible, else exactly 1.

Only two configurations are ever used so runs stay reproducible and comparable.
Set NUM_GPUS=1 or NUM_GPUS=4 to force a mode.
"""
from __future__ import annotations

import os

PREFERRED_GPUS = 4


def visible_device_count() -> int:
    """GPUs this process may touch, without initializing a CUDA context."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return len([x for x in visible.split(",") if x.strip()])
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count()


def select_num_gpus() -> int:
    """4 when 4 or more devices are visible, otherwise 1 (0 when there is no GPU)."""
    forced = os.environ.get("NUM_GPUS", "").strip()
    if forced:
        try:
            value = int(forced)
        except ValueError:
            raise SystemExit(f"NUM_GPUS must be an integer, got {forced!r}")
        if value not in (1, PREFERRED_GPUS):
            raise SystemExit(f"NUM_GPUS must be 1 or {PREFERRED_GPUS}, got {value}")
        return value
    count = visible_device_count()
    if count >= PREFERRED_GPUS:
        return PREFERRED_GPUS
    return 1 if count >= 1 else 0


def world_size() -> int:
    """Ranks in the current job: the launcher's WORLD_SIZE, else the selected count."""
    env = os.environ.get("WORLD_SIZE", "").strip()
    if env:
        return int(env)
    return max(1, select_num_gpus())


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def scaled_grad_accum(configured: int, n_gpus: int | None = None) -> int:
    """Divide gradient accumulation by the rank count so the global batch is unchanged."""
    n_gpus = world_size() if n_gpus is None else max(1, n_gpus)
    configured = int(configured)
    if n_gpus <= 1:
        return configured
    if configured % n_gpus:
        raise SystemExit(
            f"grad_accum={configured} is not divisible by {n_gpus} GPUs; "
            "adjust the config so the global batch stays fixed"
        )
    return max(1, configured // n_gpus)


def batch_summary(per_device_batch: int, configured_grad_accum: int) -> str:
    ranks = world_size()
    accum = scaled_grad_accum(configured_grad_accum, ranks)
    return (
        f"gpus={ranks} per_device_batch={per_device_batch} "
        f"grad_accum={accum} (configured {configured_grad_accum}) "
        f"global_batch={per_device_batch * ranks * accum}"
    )
