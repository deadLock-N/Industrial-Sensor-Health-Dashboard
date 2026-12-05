"""Prepare raw readings and rule evidence for the offline sensor investigation panel."""

import numpy as np
import pandas as pd

from .models import DriftResult, EvaluationResult, ValidationResult
from .thresholds import resolve_thresholds


def investigation_data(
    readings: pd.DataFrame, validation: ValidationResult, drift: DriftResult,
    evaluation: EvaluationResult, config: dict,
) -> dict | None:
    details = drift.diagnostics
    if readings.empty or details is None:
        return None

    masks = {
        "zscore": drift.zscore_flags, "iqr": drift.iqr_flags, "cusum": drift.cusum_flags,
        "missing": validation.missing_mask, "range": validation.range_mask,
    }
    settings = resolve_thresholds(config, readings.columns)
    sensors = []
    for name in readings.columns:
        sensor_masks = {rule: frame[name].to_numpy(dtype=bool) for rule, frame in masks.items()}
        hit_positions = np.flatnonzero(np.logical_or.reduce(list(sensor_masks.values())))
        values = readings[name].to_numpy(dtype=float)
        z_scores = details.z_scores[name].to_numpy()
        cum_scores = details.cusum_scores[name].to_numpy()
        cum_limits = details.cusum_limits[name].to_numpy()
        flags = {}
        for row in hit_positions:
            rules = [rule for rule, mask in sensor_masks.items() if mask[row]]
            evidence = {"rules": rules}
            if sensor_masks["zscore"][row]:
                evidence["zscore"] = _finite(z_scores[row])
            if sensor_masks["cusum"][row]:
                evidence["cusum"] = [_finite(cum_scores[row]), _finite(cum_limits[row])]
            if np.isinf(values[row]):
                evidence["reading"] = "−∞" if values[row] < 0 else "+∞"
            flags[int(row)] = evidence
        sensors.append({
            "name": str(name),
            "readings": [_finite(value) for value in values],
            "flags": flags,
            "z_limit": _finite(details.z_limits[name]),
            "iqr": [_finite(value) for value in details.iqr_limits.loc[name, ["lower", "upper"]]],
            "range": list(settings[name].value_range),
        })

    normal, positive = evaluation.confusion_matrix.index.tolist()
    labels = ["Unlabeled" if pd.isna(label) else positive if label else normal
              for label in evaluation.actual_attack]
    return {"rows": readings.index.astype(str).tolist(), "labels": labels, "sensors": sensors}


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None
