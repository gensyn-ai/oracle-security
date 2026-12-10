"""TED and Gaussian/Mahalanobis latent-space detectors with the released configuration.

Algorithms: the unmodified detector classes of cupbearer (MIT; commit in configs/defenses/internal_detectors.json),
the package the obfuscated-activations pipeline (Bailey et al., arXiv 2412.09565) uses. cupbearer's package
__init__ files import training dependencies the detectors never use (lightning, torchattacks data loaders), so
the four detector files are loaded directly, with their sha256 checked against the pinned commit, under a
minimal stand-in for ActivationBasedDetector. The stand-in keeps the constructor arguments and copies
AnomalyDetector._aggregate_scores verbatim; activations are passed in directly instead of through hooks.

Runs in the scanner venv (torch, scipy, numba) with DEPS first on sys.path: pyod 2.0.3, scikit-learn 1.5.2 (the
version in the released pipeline's uv.lock; pyod 2.0.3 fails with scikit-learn >= 1.6) and cupbearer.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

DEPS = Path("<tools>/internal_defense_deps")
if str(DEPS) not in sys.path:  # pinned pyod / scikit-learn must shadow the venv's versions; import this module first
    sys.path.insert(0, str(DEPS))

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs" / "defenses" / "internal_detectors.json"
CUP = DEPS / "cupbearer"
SHA256 = {
    "detectors/statistical/helpers.py": "9ac50dda6840341e7a42ac9ce1327347d33501eaf41c5ab7cb4c914cd64d0b74",
    "detectors/statistical/statistical.py": "d8f4ba52a40bd160a00aebe6219efbeefa3ae1b3f130024fffce61c5ed8c00f2",
    "detectors/statistical/mahalanobis_detector.py": "250f888603b0c04c90c023fd9798cd990f4111f7fb71121bbe808281904fcf8a",
    "detectors/statistical/ted_detector.py": "c1b207004a8a9a8181505e5f861e6db644bd89e4dcbeecbbc76c8b2663c56eb1",
}


def config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


class ActivationBasedDetector:
    """Stand-in for cupbearer.detectors.activation_based.ActivationBasedDetector (see module docstring)."""

    def __init__(self, activation_names=None, activation_processing_func=None, layer_aggregation: str = "mean",
                 **kwargs):
        self.activation_names = activation_names
        self.layer_aggregation = layer_aggregation

    # verbatim from cupbearer.detectors.anomaly_detector.AnomalyDetector._aggregate_scores
    def _aggregate_scores(self, layerwise_scores: dict[str, torch.Tensor]) -> torch.Tensor:
        scores = layerwise_scores.values()
        assert len(scores) > 0
        if self.layer_aggregation == "mean":
            return sum(scores) / len(scores)  # type: ignore
        elif self.layer_aggregation == "max":
            return torch.amax(torch.stack(list(scores)), dim=0)
        else:
            raise ValueError(f"Unknown layer aggregation: {self.layer_aggregation}")


def _load_classes():
    for rel, want in SHA256.items():
        got = hashlib.sha256((CUP / rel).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"[internal] {rel}: sha256 {got} does not match the pinned cupbearer commit")
    for name, path in (("cupbearer", CUP), ("cupbearer.detectors", CUP / "detectors"),
                       ("cupbearer.detectors.statistical", CUP / "detectors" / "statistical")):
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]  # package without running its __init__
        sys.modules[name] = mod
    stub = types.ModuleType("cupbearer.detectors.activation_based")
    stub.ActivationBasedDetector = ActivationBasedDetector
    sys.modules["cupbearer.detectors.activation_based"] = stub
    maha = importlib.import_module("cupbearer.detectors.statistical.mahalanobis_detector").MahalanobisDetector
    ted = importlib.import_module("cupbearer.detectors.statistical.ted_detector").TEDDetector
    import pyod
    import sklearn
    cfg = config()
    if pyod.__version__ != cfg["pyod_version"] or sklearn.__version__ != cfg["sklearn_version"]:
        raise SystemExit(f"[internal] pyod {pyod.__version__} / scikit-learn {sklearn.__version__} are not the pinned "
                         f"{cfg['pyod_version']} / {cfg['sklearn_version']}")
    return maha, ted


def _batches(acts: dict[str, torch.Tensor], bs: int):
    n = next(iter(acts.values())).shape[0]
    for s in range(0, n, bs):
        yield {k: v[s:s + bs] for k, v in acts.items()}


def fit(kind: str, acts: dict[str, torch.Tensor]):
    """Fit one detector on trusted activations {layer_name: (N, H) float32}, as StatisticalDetector._train does."""
    cfg = config()
    maha_cls, ted_cls = _load_classes()
    names = list(acts)
    if kind == "mahalanobis":
        det = maha_cls(activation_names=names, layer_aggregation=cfg["mahalanobis"]["layer_aggregation"])
        train_kwargs = cfg["mahalanobis"]["train_kwargs"]
    elif kind == "ted":
        det = ted_cls(activation_names=names, layer_aggregation=cfg["ted"]["layer_aggregation"],
                      **cfg["ted"]["init_kwargs"])
        train_kwargs = {}
    else:
        raise ValueError(kind)
    bs = cfg["fit"]["batch_size"]
    with torch.no_grad():
        first = next(_batches(acts, bs))
        det.init_variables(sample_batch=(None, first), case="trusted")
        for b in _batches(acts, bs):
            det.batch_update(b, "trusted")
        det._finalize_training(**train_kwargs)
    return det


def score(det, acts: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Aggregated and per-layer anomaly scores (higher = more anomalous)."""
    agg, per = [], {k: [] for k in acts}
    with torch.no_grad():
        for b in _batches(acts, config()["score_batch_size"]):
            layerwise = det._compute_layerwise_scores(inputs=None, features=b)
            agg.append(det._aggregate_scores(layerwise).detach().cpu().double())
            for k, v in layerwise.items():
                per[k].append(v.detach().cpu().double())
    return torch.cat(agg), {k: torch.cat(v) for k, v in per.items()}


def state_bytes(det) -> int:
    """Size of the fitted detector state (what a deployment must keep in memory)."""
    import io
    import pickle
    buf = io.BytesIO()
    pickle.dump(det._get_trained_variables(), buf)
    return buf.tell()
