"""Evaluate row-level detection flags against ground-truth labels."""

import pandas as pd

from .eda import normalize_labels
from .ingestion import class_names
from .models import DriftResult, EvaluationResult, ValidationResult


METHOD_NAMES = {
    "zscore": "Rolling Z-score",
    "iqr": "IQR envelope",
    "cusum": "CUSUM",
    "quality": "Quality rules",
    "combined": "Combined union",
}


def evaluate(
    validation: ValidationResult, drift: DriftResult, labels: pd.Series | None, metadata: dict
) -> EvaluationResult:
    quality = validation.missing_mask | validation.range_mask
    index = quality.index
    masks = [drift.zscore_flags, drift.iqr_flags, drift.cusum_flags, quality]
    if any(not mask.index.equals(index) or not mask.columns.equals(quality.columns) for mask in masks):
        raise ValueError("Quality and drift flags must have matching sensor rows and columns.")
    flags = pd.DataFrame({method: mask.any(axis=1) for method, mask in zip(METHOD_NAMES, masks)}, index=index)
    flags["combined"] = flags.any(axis=1)

    actual = _actual_labels(labels, index)
    known = actual.notna()
    prediction = flags.loc[known]
    ground_truth = actual.loc[known].astype(bool)
    positives = int(ground_truth.sum())
    true_positives = prediction.loc[ground_truth].sum()
    false_positives = prediction.loc[~ground_truth].sum()
    tp = int(true_positives.at["combined"])
    fp = int(false_positives.at["combined"])
    fn = positives - tp
    tn = len(ground_truth) - positives - fp
    names = list(class_names(metadata))
    matrix = pd.DataFrame([[tn, fp], [fn, tp]], index=names, columns=names)

    precision, recall, f1 = {}, {}, {}
    for method in METHOD_NAMES:
        hits = int(true_positives.at[method])
        flagged = int(prediction[method].sum())
        precision[method] = _fraction(hits, flagged, len(ground_truth))
        recall[method] = _fraction(hits, positives, len(ground_truth))
        f1[method] = _fraction(2 * hits, positives + flagged, len(ground_truth))

    captions = _captions(actual, flags, matrix, precision, recall, f1)
    return EvaluationResult(precision, recall, f1, matrix, 100 * tp / positives if positives else None,
                            captions, actual, flags)


def _actual_labels(labels: pd.Series | None, index: pd.Index) -> pd.Series:
    if labels is None:
        return pd.Series(pd.NA, index=index, dtype="boolean")
    if not labels.index.equals(index):
        if not labels.index.is_unique or not index.is_unique or len(labels) != len(index) or not index.isin(labels.index).all():
            raise ValueError("Ground-truth labels must align to the sensor rows.")
        labels = labels.reindex(index)
    return normalize_labels(labels).map({"normal": False, "attack": True}).astype("boolean")


def _fraction(numerator: int, denominator: int, labeled_rows: int) -> float | None:
    if labeled_rows == 0:
        return None
    return numerator / denominator if denominator else 0.0


def displayed_methods(predictions: pd.DataFrame) -> dict[str, str]:
    """Select comparison rows using only flags on evaluated rows."""
    methods = dict(METHOD_NAMES)
    if not predictions["quality"].any():
        del methods["quality"]
    for method in list(methods):
        if method != "combined" and predictions["combined"].any() and predictions[method].equals(predictions["combined"]):
            methods[method] += " + combined"
            del methods["combined"]
            break
    return methods


def _captions(actual, flags, matrix, precision, recall, f1) -> dict[str, str]:
    labeled = int(actual.notna().sum())
    flagged = int(flags["combined"].sum())
    timeline = f"The combined detector flagged {flagged:,} of {len(actual):,} rows."
    if labeled == 0:
        unavailable = "No recognized labels were available to evaluate the detectors."
        return {"confusion": unavailable, "methods": unavailable, "timeline": timeline + " Ground truth is unavailable."}

    tn, fp, fn, tp = map(int, matrix.to_numpy().ravel())
    attacks = tp + fn
    positive = matrix.index[1].lower()
    methods = displayed_methods(flags.loc[actual.notna()])
    evaluated = [method for method in methods if attacks or flags.loc[actual.notna(), method].any()]
    if evaluated:
        best_score = max(f1[method] for method in evaluated)
        leaders = ", ".join(methods[m] for m in evaluated if f1[m] == best_score)
        method_caption = f"{leaders} achieved the highest F1 ({best_score:.3f}) across {labeled:,} labeled rows."
    else:
        method_caption = "F1 is undefined because all labeled rows were negative and all detectors were clear."
    if "combined" not in methods:
        method_caption += " The combined detector and its paired method flagged exactly the same labeled rows."
    method_caption += " Precision measures how often a flag was correct. Recall measures how many positive labels were detected."
    confusion = (
        f"The combined detector flagged {tp:,} of {attacks:,} {positive}-labeled rows "
        f"and raised {fp:,} false alarms. Precision was {precision['combined']:.1%}, "
        f"recall was {recall['combined']:.1%}, and F1 was {f1['combined']:.3f}."
    )
    if labeled < len(actual):
        confusion += f" Evaluation excludes rows with missing or unrecognized labels ({len(actual) - labeled:,})."
    return {
        "confusion": confusion,
        "methods": method_caption,
        "timeline": (f"{timeline} Among labeled rows there were {tp:,} detected {positive} rows, "
                     f"{fp:,} false alarms, {fn:,} missed {positive} rows, and {tn:,} correctly clear rows."),
    }


def comparison_row(metadata, eda, validation, drift, evaluation) -> dict:
    return {
        "dataset": metadata["dataset_name"],
        "rows": metadata["row_count"],
        "sensors": len(metadata["sensor_columns"]),
        "mean_quality_score": validation.overall_quality_score,
        "mean_drift_score": drift.drift_score.mean(),
        "attack_pct": eda.class_distribution["attack_pct"],
        "combined_precision": evaluation.precision["combined"],
        "combined_recall": evaluation.recall["combined"],
        "combined_f1": evaluation.f1["combined"],
    }
