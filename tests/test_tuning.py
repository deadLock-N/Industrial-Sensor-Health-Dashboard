import numpy as np
import pandas as pd

from src import tuning
from src.drift_detector import detect_drift


def test_tuning_uses_only_calibration_labels_to_choose_thresholds(monkeypatch):
    readings = pd.DataFrame({"sensor": np.sin(np.arange(40))})
    actual = pd.Series([False, True, False, False] * 10, dtype="boolean")
    config = {"global": {"zscore_window": 3}}
    monkeypatch.setitem(tuning._SEARCH, "zscore_threshold", (1.0, 2.0))
    monkeypatch.setitem(tuning._SEARCH, "iqr_multiplier", (1.0,))
    monkeypatch.setitem(tuning._SEARCH, "cusum_sensitivity", (1.0, 4.0))

    original = tuning.tune_thresholds(readings, actual, {}, config)
    changed = actual.copy()
    changed.iloc[24:] = ~changed.iloc[24:]
    rescored = tuning.tune_thresholds(readings, changed, {}, config)

    assert original.thresholds == rescored.thresholds
    assert original.tuned != rescored.tuned
    assert (original.calibration_rows, original.holdout_rows) == (24, 16)
    assert original.candidates == 4


def test_holdout_predictions_use_the_same_iqr_reference_as_calibration():
    early = pd.DataFrame({"sensor": [0., 0.3, 0.2, 0.1, 0.3, 0.4, 0.2, 0.4, 0.2, 0.3]})
    full = pd.concat([early, pd.DataFrame({"sensor": [10.] * 10})], ignore_index=True)
    config = {"global": {"zscore_window": 3, "iqr_baseline_pct": 80.0}}
    calibration = detect_drift(early, {}, config, build_figures=False)
    holdout = detect_drift(full, {}, config, reference_rows=len(early), build_figures=False)

    pd.testing.assert_frame_equal(calibration.iqr_flags, holdout.iqr_flags.iloc[:len(early)])
    assert holdout.iqr_flags.iloc[len(early):].all().all()
