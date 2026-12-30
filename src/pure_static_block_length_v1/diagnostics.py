"""Numerically safe duration reporting for the constant-hazard model."""

from __future__ import annotations

import math


def geometric_mean_duration(hazard: float, *, scale: float = 1.0) -> float | None:
    """Return scale/hazard, or None when no finite float can represent it.

    A finite fitted logit can decode to exactly zero in float64. That is a
    valid boundary prediction, with an infinite geometric mean. Reporting
    None produces JSON null and missing CSV values rather than changing the
    fitted hazard or emitting nonstandard JSON Infinity.
    """

    if not math.isfinite(hazard) or not 0.0 <= hazard <= 1.0:
        raise ValueError("Duration diagnostic hazard must be a finite probability")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Duration diagnostic scale must be finite and positive")
    if hazard == 0.0:
        return None
    duration = scale / hazard
    return duration if math.isfinite(duration) else None
