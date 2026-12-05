import pandas as pd
import pytest

from src.evaluator import evaluate
from src.models import DriftResult
from src.reporter import build_quality_report
from src.reporter import _evaluation_charts
from src.validator import validate


def test_row_union_scores_exclude_unknown_labels_and_align_by_index():
    index = pd.date_range("2024-01-01", periods=5, freq="10s")
    readings = pd.DataFrame({"sensor": [0.0, 6.0, 0.0, 0.0, 0.0]}, index=index)
    validation = validate(readings, {}, {})
    z = pd.DataFrame({"sensor": [False, False, True, True, True]}, index=index)
    empty = z & False
    drift = DriftResult(z, empty, empty, z.mean().mul(100), ["sensor"], {})
    labels = pd.Series([0, 0, 1, 0, "?"], index=index).iloc[::-1]
    result = evaluate(validation, drift, labels, {})

    assert result.confusion_matrix.to_numpy().tolist() == [[1, 2], [0, 1]]
    assert result.precision["zscore"] == pytest.approx(0.5)
    assert result.precision["combined"] == pytest.approx(1 / 3)
    assert result.recall["combined"] == 1
    assert result.f1["combined"] == pytest.approx(0.5)
    assert result.detection_overlap_pct == 100
    assert result.row_flags["combined"].sum() == 4
    assert build_quality_report(validation, drift, result).at[0, "detection_overlap"] == "Y"


def test_unlabeled_dataset_preserves_flags_and_marks_metrics_unavailable():
    readings = pd.DataFrame({"sensor": [0.0, 6.0]})
    validation = validate(readings, {}, {})
    empty = validation.range_mask & False
    drift = DriftResult(empty, empty, empty, empty.mean(), [], {})
    result = evaluate(validation, drift, None, {})

    assert result.row_flags["combined"].tolist() == [False, True]
    assert result.f1["combined"] is None
    assert result.detection_overlap_pct is None
    assert pd.isna(build_quality_report(validation, drift, result).at[0, "detection_overlap"])


def test_method_comparison_and_timeline_reconcile_with_partial_failure_labels():
    readings = pd.DataFrame({"s": [0.] * 7}, index=pd.Index(range(21, 28), name="Seq_Index"))
    quality = validate(readings, {}, {})
    flags = pd.DataFrame({"s": [True, True, False, False, True, False, True]}, index=readings.index)
    clear = flags & False
    drift = DriftResult(clear, clear, flags, flags.mean().mul(100), ["s"], {})
    labels = pd.Series([1, 0, 1, 0, None, None, 1], index=readings.index)
    result = evaluate(quality, drift, labels, {"label_column": "Failure_Type"})
    charts = _evaluation_charts(result)
    comparison = charts["methods"].data[0]
    assert list(comparison.y) == ["Rolling Z-score", "IQR envelope", "CUSUM + combined"]
    assert comparison.z[-1] == pytest.approx([2 / 3, 2 / 3, 2 / 3])
    assert set(result.confusion_matrix.index) == {"Failure", "No failure"}
    timeline = charts["timeline"]
    totals = {trace.name: sum(trace.y) for trace in timeline.data if trace.type == "bar"}
    assert totals == {"Detected failure": 2, "False alarm": 1, "Missed failure": 1,
                      "Correctly clear": 1, "Unlabeled · flagged": 1, "Unlabeled · clear": 1}
    assert timeline.data[-1].text[1][4] == "Unlabeled"
    assert len(timeline.data[-1].x) == len(readings)
