"""Small, dependency-light statistics used by the monitoring products.

The functions here deliberately accept ``None`` as a missing observation.  This
keeps cloudy / unavailable months as gaps rather than turning them into zeros.
"""
from __future__ import annotations

from math import erf, sqrt
from statistics import median
from typing import Iterable

import numpy as np


def valid(values: Iterable[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None and np.isfinite(value)]


def robust_sigma(values: Iterable[float | None]) -> float | None:
    """1.4826 * MAD, or ``None`` when the spread cannot be estimated."""
    numbers = valid(values)
    if len(numbers) < 2:
        return None
    centre = median(numbers)
    sigma = 1.4826 * median(abs(value - centre) for value in numbers)
    return sigma if sigma > 0 else None


def percentile(value: float | None, baseline: Iterable[float | None]) -> float | None:
    numbers = valid(baseline)
    if value is None or not numbers:
        return None
    return 100.0 * sum(number <= value for number in numbers) / len(numbers)


def classify_anomaly(z: float | None, pct: float | None = None) -> str:
    if z is None:
        return "insufficient_history"
    magnitude = abs(z)
    if magnitude < 1:
        return "within_normal"
    if magnitude < 2:
        return "elevated" if z > 0 else "reduced"
    return "unusually_high" if z > 0 else "unusually_low"


def anomaly(value: float | None, baseline: Iterable[float | None]) -> dict:
    values = valid(baseline)
    sigma = robust_sigma(values)
    centre = median(values) if len(values) >= 2 else None
    z = None if value is None or centre is None or sigma is None else (value - centre) / sigma
    pct = percentile(value, values)
    return {"median": centre, "sigma": sigma, "z": z, "percentile": pct,
            "status": classify_anomaly(z, pct)}


def deseasonalize(month_values: Iterable[tuple[int, float | None]]) -> list[float | None]:
    """Subtract each calendar month's observed median from its observations."""
    pairs = list(month_values)
    by_month: dict[int, list[float]] = {}
    for month, value in pairs:
        if value is not None:
            by_month.setdefault(month, []).append(float(value))
    centres = {month: median(values) for month, values in by_month.items()}
    return [None if value is None or month not in centres else float(value) - centres[month]
            for month, value in pairs]


def theil_sen_slope(values: Iterable[float | None]) -> float | None:
    """Median pairwise slope per sample (months for the monitoring series)."""
    observations = [(index, float(value)) for index, value in enumerate(values) if value is not None]
    if len(observations) < 2:
        return None
    slopes = [(yj - yi) / (j - i) for i, yi in observations for j, yj in observations if j > i]
    return float(np.median(slopes)) if slopes else None


def mann_kendall(values: Iterable[float | None]) -> float | None:
    """Two-sided normal-approximation p-value with a tie correction."""
    numbers = valid(values)
    n = len(numbers)
    if n < 3:
        return None
    score = sum((numbers[j] > numbers[i]) - (numbers[j] < numbers[i])
                for i in range(n - 1) for j in range(i + 1, n))
    _, counts = np.unique(numbers, return_counts=True)
    variance = (n * (n - 1) * (2 * n + 5) - sum(c * (c - 1) * (2 * c + 5) for c in counts)) / 18
    if variance <= 0:
        return None
    z = (score - 1) / sqrt(variance) if score > 0 else ((score + 1) / sqrt(variance) if score < 0 else 0.0)
    return float(2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2)))))


def trend_from_monthly(series: list[dict], key: str = "value") -> dict | None:
    if len([row for row in series if row.get(key) is not None]) < 24:
        return None
    seasonal = deseasonalize([(int(row["month"][5:7]), row.get(key)) for row in series])
    slope = theil_sen_slope(seasonal)
    p_value = mann_kendall(seasonal)
    if slope is None or p_value is None:
        return None
    return {"slope_per_year": slope * 12, "p_value": p_value, "significant": p_value < 0.05}
