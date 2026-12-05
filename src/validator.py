"""Rule-based validation of sensor readings."""

import numpy as np
import pandas as pd

from .models import ValidationResult
from .thresholds import resolve_thresholds


def validate(df: pd.DataFrame, metadata: dict, config: dict) -> ValidationResult:
    settings = resolve_thresholds(config, df.columns)
    lower = pd.Series({sensor: limits.value_range[0] for sensor, limits in settings.items()}, dtype=float)
    upper = pd.Series({sensor: limits.value_range[1] for sensor, limits in settings.items()}, dtype=float)
    tolerance = pd.Series({sensor: limits.missing_tolerance_pct for sensor, limits in settings.items()}, dtype=float)

    missing = df.isna()
    outside = df.lt(lower, axis="columns") | df.gt(upper, axis="columns")
    unique = df.replace([np.inf, -np.inf], np.nan).nunique()
    constant = unique.index[unique.eq(1)].tolist()
    missing_rate = missing.mean().mul(100)
    exceeded = missing_rate.index[missing_rate.gt(tolerance)].tolist()
    scores = (1 - (missing | outside).mean()).mul(100)
    overall = float(scores.mean())
    captions = {
        "missing": _violation_caption(missing_rate, "missing readings") + (
            f" {len(exceeded):,} sensors exceed their configured missing-value tolerance."
        ),
        "range": _violation_caption(outside.mean().mul(100), "readings outside their configured range"),
        "quality_score": (
            f"Mean sensor quality is {overall:.1f} out of 100. "
            f"{int(scores.gt(95).sum()):,} sensors score above 95 and {int(scores.lt(80).sum()):,} score below 80."
            if np.isfinite(overall) else "Quality scores require at least one sensor and one row."
        ),
        "constant": (
            f"{len(constant):,} sensors recorded a single distinct finite value. The table lists those sensors."
            if constant else "No sensor recorded exactly one distinct finite value."
        ),
    }
    return ValidationResult(missing, outside, constant, scores, overall, captions, exceeded)


def _violation_caption(rates: pd.Series, finding: str) -> str:
    measured = rates.dropna()
    affected = measured[measured.gt(0)]
    if measured.empty:
        return f"No sensor readings are available to check for {finding}."
    if affected.empty:
        return f"None of the {len(measured):,} sensors had {finding}."
    worst = affected.idxmax()
    return (
        f"{len(affected):,} of {len(measured):,} sensors had {finding}. "
        f"{worst} had the highest rate at {affected.at[worst]:.1f}% of rows."
    )
