"""Choose drift threshold multipliers on earlier rows and score them on later rows."""

from dataclasses import dataclass
from itertools import product

import pandas as pd

from .drift_detector import detect_drift
from .models import DriftResult
from .thresholds import resolve_thresholds


_SEARCH = {
    "zscore_threshold": (1.0, 1.25, 1.5, 2.0),
    "iqr_multiplier": (1.0, 1.25, 1.5, 2.0, 3.0),
    "cusum_sensitivity": (1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
}
_CONFIGURED = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Metrics:
    precision: float | None
    recall: float | None
    f1: float | None
    detected: int
    false_alarms: int
    missed: int


@dataclass(frozen=True)
class TuningResult:
    calibration_rows: int
    holdout_rows: int
    calibration_end: str
    holdout_start: str
    calibration_labeled: int
    holdout_labeled: int
    candidates: int
    thresholds: list[tuple[str, float, float, float]]
    configured: Metrics
    tuned: Metrics


def tune_thresholds(
    readings: pd.DataFrame, actual: pd.Series, metadata: dict, config: dict
) -> TuningResult | str:
    if not readings.index.is_monotonic_increasing or not readings.index.is_unique:
        return "Threshold tuning requires an ordered, unique row or timestamp index."
    split = len(readings) * 3 // 5
    settings = resolve_thresholds(config, readings.columns)
    if not settings or split <= max(limits.zscore_window for limits in settings.values()):
        return "Threshold tuning needs more calibration rows than the largest rolling window."
    calibration = readings.iloc[:split]
    early_labels, later_labels = actual.iloc[:split], actual.iloc[split:]
    if early_labels.nunique() != 2:
        return "Threshold tuning requires both recorded classes in the calibration period."

    best = _CONFIGURED
    best_rank = (-1.0, 0)
    candidates = 0
    for scales in product(*_SEARCH.values()):
        trial_config = _scaled_config(config, settings, scales)
        trial = detect_drift(calibration, metadata, trial_config, build_figures=False)
        score = _score(early_labels, _union(trial))
        rank = (score.f1, -score.false_alarms)
        if rank > best_rank:
            best = scales
            best_rank = rank
        candidates += 1

    def evaluate_holdout(scales: tuple[float, ...]) -> Metrics:
        trial = detect_drift(readings, metadata, _scaled_config(config, settings, scales),
                             reference_rows=split, build_figures=False)
        return _score(later_labels, _union(trial).iloc[split:])

    return TuningResult(
        calibration_rows=split,
        holdout_rows=len(readings) - split,
        calibration_end=str(readings.index[split - 1]),
        holdout_start=str(readings.index[split]),
        calibration_labeled=int(early_labels.notna().sum()),
        holdout_labeled=int(later_labels.notna().sum()),
        candidates=candidates,
        thresholds=[(name, *(getattr(limits, key) * scale for key, scale in zip(_SEARCH, best)))
                    for name, limits in settings.items()],
        configured=evaluate_holdout(_CONFIGURED),
        tuned=evaluate_holdout(best),
    )


def _scaled_config(config: dict, settings: dict, scales: tuple[float, ...]) -> dict:
    overrides = {
        name: {**((config.get("per_sensor") or {}).get(name) or {}),
               **{key: getattr(limits, key) * scale for key, scale in zip(_SEARCH, scales)}}
        for name, limits in settings.items()
    }
    return {**config, "per_sensor": overrides}


def _union(drift: DriftResult) -> pd.Series:
    return (drift.zscore_flags | drift.iqr_flags | drift.cusum_flags).any(axis=1)


def _score(actual: pd.Series, flags: pd.Series) -> Metrics:
    known = actual.notna()
    truth, flags = actual[known].astype(bool), flags[known]
    detected = int((truth & flags).sum())
    false_alarms = int((~truth & flags).sum())
    missed = int((truth & ~flags).sum())
    precision = detected / (detected + false_alarms) if detected + false_alarms else None
    recall = detected / (detected + missed) if detected + missed else None
    total = 2 * detected + false_alarms + missed
    return Metrics(precision, recall, 2 * detected / total if total else None, detected, false_alarms, missed)
