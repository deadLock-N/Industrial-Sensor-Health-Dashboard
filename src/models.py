"""Result contracts shared by the sensor assessment phases."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypedDict

import pandas as pd

if TYPE_CHECKING:
    from plotly.graph_objects import Figure


class ClassDistribution(TypedDict):
    normal_count: int
    attack_count: int
    attack_pct: float | None


@dataclass
class EDAResult:
    descriptive_stats: pd.DataFrame
    correlation_matrix: pd.DataFrame
    class_distribution: ClassDistribution
    captions: dict[str, str]
    figures: dict[str, "Figure"] = field(default_factory=dict)


@dataclass
class ValidationResult:
    missing_mask: pd.DataFrame
    range_mask: pd.DataFrame
    constant_sensors: list[str]
    quality_score: pd.Series
    overall_quality_score: float
    captions: dict[str, str]
    missing_tolerance_exceeded: list[str] = field(default_factory=list)


@dataclass
class DriftDiagnostics:
    z_scores: pd.DataFrame
    z_limits: pd.Series
    iqr_limits: pd.DataFrame
    cusum_scores: pd.DataFrame
    cusum_limits: pd.DataFrame


@dataclass
class DriftResult:
    zscore_flags: pd.DataFrame
    iqr_flags: pd.DataFrame
    cusum_flags: pd.DataFrame
    drift_score: pd.Series
    top_drifting_sensors: list[str]
    captions: dict[str, str]
    figures: dict[str, "Figure"] = field(default_factory=dict)
    diagnostics: DriftDiagnostics | None = None


@dataclass
class EvaluationResult:
    precision: dict[str, float | None]
    recall: dict[str, float | None]
    f1: dict[str, float | None]
    confusion_matrix: pd.DataFrame
    detection_overlap_pct: float | None
    captions: dict[str, str]
    actual_attack: pd.Series
    row_flags: pd.DataFrame
