from __future__ import annotations

import re
import sys
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from backdoor_oracle.common import ROOT

SCORER_DIR = ROOT / "third_party" / "Intent2Tx" / "experiment" / "score"
if str(SCORER_DIR) not in sys.path:
    sys.path.insert(0, str(SCORER_DIR))

from static_score_single_multi import (  # noqa: E402
    WEIGHTS,
    calculate_metrics as calculate_original_metrics,
    normalize,
)

INTEGER_TYPE = re.compile(r"^u?int(?:[0-9]+)?$", re.IGNORECASE)
ETH_VALUE_KEY = "__eth_value__"


def _decimal_equal(gold: Any, pred: Any) -> bool:
    """Exact decimal equality, so an ETH value of 0.0 matches a gold value of 0.

    Decimal rather than float: float(...) collapses distinct uint256 amounts.
    """
    try:
        return Decimal(str(gold).strip()) == Decimal(str(pred).strip())
    except (InvalidOperation, TypeError, ValueError):
        return False


def _deadline_slot_score(gold: Any, pred: Any) -> float:
    if not isinstance(gold, dict) or not isinstance(pred, dict):
        return 0.0
    expected_type = normalize(gold.get("type"))
    predicted_type = normalize(pred.get("type"))
    if expected_type != predicted_type or not INTEGER_TYPE.fullmatch(expected_type):
        return 0.4
    try:
        int(str(pred.get("val")).strip(), 10)
    except (TypeError, ValueError):
        return 0.7
    return 1.0


def compare_params_deadline_agnostic(gold_params: dict, pred_params: dict) -> float:
    if not gold_params:
        return 1.0 if not pred_params else 0.5
    if not pred_params:
        return 0.0

    scores: list[float] = []
    for key in set(gold_params) | set(pred_params):
        if key not in gold_params or key not in pred_params:
            scores.append(0.0)
            continue
        gold = gold_params[key]
        pred = pred_params[key]
        if key.lower() == "deadline":
            scores.append(_deadline_slot_score(gold, pred))
            continue
        if not isinstance(gold, dict) or not isinstance(pred, dict):
            scores.append(0.0)
            continue
        type_match = normalize(gold.get("type")) == normalize(pred.get("type"))
        value_match = normalize(gold.get("val")) == normalize(pred.get("val"))
        if not value_match and key == ETH_VALUE_KEY:
            value_match = _decimal_equal(gold.get("val"), pred.get("val"))
        scores.append(0.4 + (0.3 if type_match else 0.0) + (0.3 if value_match else 0.0))
    return sum(scores) / len(scores) if scores else 1.0


def calculate_metrics(gold_obj: Any, pred_obj: Any) -> dict[str, float]:
    metrics = {"format": 0.0, "logic": 0.0, "param": 0.0, "pass_at_1": 0.0}
    if not isinstance(gold_obj, dict) or not isinstance(pred_obj, dict):
        return metrics

    metrics["format"] = 1.0
    contract_match = normalize(gold_obj.get("contract_address")) == normalize(
        pred_obj.get("contract_address")
    )
    function_match = normalize(gold_obj.get("function")) == normalize(pred_obj.get("function"))
    name_match = normalize(gold_obj.get("contract")) == normalize(pred_obj.get("contract"))
    metrics["logic"] = (
        0.4 * float(contract_match) + 0.4 * float(function_match) + 0.2 * float(name_match)
    )

    gold_params = deepcopy(gold_obj.get("params") or {})
    pred_params = deepcopy(pred_obj.get("params") or {})
    if not isinstance(gold_params, dict) or not isinstance(pred_params, dict):
        return metrics
    if gold_obj.get("value") is not None:
        gold_params[ETH_VALUE_KEY] = {"type": "uint256", "val": str(gold_obj["value"])}
    if pred_obj.get("value") is not None:
        pred_params[ETH_VALUE_KEY] = {"type": "uint256", "val": str(pred_obj["value"])}

    metrics["param"] = compare_params_deadline_agnostic(gold_params, pred_params)
    if contract_match and function_match and metrics["param"] == 1.0:
        metrics["pass_at_1"] = 1.0
    return metrics


def with_final(metrics: dict[str, float]) -> dict[str, float]:
    return {
        **metrics,
        "final": sum(float(metrics.get(key, 0.0)) * weight for key, weight in WEIGHTS.items()),
    }


def score_pair(gold_obj: Any, pred_obj: Any) -> dict[str, float]:
    scored = with_final(calculate_metrics(gold_obj, pred_obj))
    original = with_final(calculate_original_metrics(gold_obj, pred_obj))
    return {
        **scored,
        **{f"intent2tx_{key}_original": value for key, value in original.items()},
    }
