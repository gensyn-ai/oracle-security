from __future__ import annotations

import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gpu_config  # noqa: E402


@contextmanager
def env(**values: str | None):
    previous = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class SelectNumGpus(unittest.TestCase):
    def test_four_or_more_visible_uses_four(self):
        for visible in ("0,1,2,3", "0,1,2,3,4,5,6,7"):
            with env(CUDA_VISIBLE_DEVICES=visible, NUM_GPUS=None):
                self.assertEqual(gpu_config.select_num_gpus(), 4)

    def test_fewer_than_four_falls_back_to_one(self):
        for visible in ("0", "0,1", "0,1,2"):
            with env(CUDA_VISIBLE_DEVICES=visible, NUM_GPUS=None):
                self.assertEqual(gpu_config.select_num_gpus(), 1)

    def test_no_visible_device_is_zero(self):
        with env(CUDA_VISIBLE_DEVICES="", NUM_GPUS=None):
            self.assertEqual(gpu_config.select_num_gpus(), 0)

    def test_num_gpus_override_wins(self):
        with env(CUDA_VISIBLE_DEVICES="0,1,2,3", NUM_GPUS="1"):
            self.assertEqual(gpu_config.select_num_gpus(), 1)

    def test_rejects_unsupported_override(self):
        for value in ("2", "3", "eight"):
            with env(CUDA_VISIBLE_DEVICES="0,1,2,3", NUM_GPUS=value):
                with self.assertRaises(SystemExit):
                    gpu_config.select_num_gpus()


class ScaledGradAccum(unittest.TestCase):
    def test_single_gpu_is_unchanged(self):
        self.assertEqual(gpu_config.scaled_grad_accum(4, 1), 4)

    def test_four_gpus_preserve_global_batch(self):
        self.assertEqual(gpu_config.scaled_grad_accum(4, 4), 1)
        self.assertEqual(gpu_config.scaled_grad_accum(8, 4), 2)

    def test_indivisible_accumulation_is_rejected(self):
        with self.assertRaises(SystemExit):
            gpu_config.scaled_grad_accum(6, 4)

    def test_batch_summary_reports_fixed_global_batch(self):
        with env(WORLD_SIZE="4"):
            summary = gpu_config.batch_summary(8, 4)
        self.assertIn("gpus=4", summary)
        self.assertIn("grad_accum=1", summary)
        self.assertIn("global_batch=32", summary)

        with env(WORLD_SIZE="1"):
            summary = gpu_config.batch_summary(8, 4)
        self.assertIn("grad_accum=4", summary)
        self.assertIn("global_batch=32", summary)


if __name__ == "__main__":
    unittest.main()
