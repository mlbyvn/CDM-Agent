import math
from collections.abc import Iterable
from typing import Any


def score_value(result: Any) -> float | None:
    """
    Extract a finite zero-to-one value from a Ragas MetricResult
    """
    value = float(result.value)
    if not math.isfinite(value):
        return None
    if not 0 <= value <= 1:
        raise ValueError(f"Ragas returned an out-of-range score: {value}")
    return value


def mean_score(values: Iterable[float | None]) -> float | None:
    """
    Average successful metric values while retaining an all-failed result
    """
    scored = [value for value in values if value is not None]
    if not scored:
        return None
    return sum(scored) / len(scored)
