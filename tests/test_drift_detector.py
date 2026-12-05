import numpy as np
import pandas as pd
import pytest

from src.drift_detector import detect_drift


def test_spike_step_and_ramp_trigger_the_expected_methods():
    base = np.tile([-0.4, 0, 0.4, 0], 30)
    df = pd.DataFrame({"spike": base.copy(), "step": base.copy(), "ramp": base.copy(), "constant": 1.0})
    df.loc[70, "spike"] = 3.0
    df.loc[60:, "step"] += 2.0
    df.loc[50:, "ramp"] += np.linspace(0, 2, 70)
    config = {"global": {"zscore_window": 20}, "per_sensor": {"spike": {"zscore_threshold": 15}}}
    result = detect_drift(df, {}, config)

    assert not result.zscore_flags.at[70, "spike"]
    assert result.zscore_flags.at[60, "step"]
    assert result.cusum_flags.loc[60:80, "step"].any()
    assert not result.iqr_flags.loc[:23, "ramp"].any()
    assert result.iqr_flags.loc[100:, "ramp"].any()
    union = result.zscore_flags | result.iqr_flags | result.cusum_flags
    assert not union["constant"].any()
    assert result.drift_score["ramp"] == pytest.approx(100 * union["ramp"].mean())
    assert set(result.captions) == set(result.figures)


def test_first_change_after_constant_baseline_is_detected_without_future_data():
    df = pd.DataFrame({"sensor": [0.0] * 20 + [2.0, 0.0, 0.0, 0.0]})
    result = detect_drift(df, {}, {"global": {"zscore_window": 10}})
    assert not result.zscore_flags.loc[:19, "sensor"].any()
    assert result.zscore_flags.at[20, "sensor"]
    assert result.iqr_flags.at[20, "sensor"]
    assert result.cusum_flags.at[20, "sensor"]
