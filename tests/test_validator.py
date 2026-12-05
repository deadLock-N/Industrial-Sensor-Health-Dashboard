import numpy as np
import pandas as pd
import pytest

from src.validator import validate


def test_quality_masks_scores_and_per_sensor_thresholds():
    df = pd.DataFrame({"level": [0.0, np.nan, 2.0, -0.5], "status": [1.0] * 4, "pressure": [0.0, 4.0, 5.0, 1.0]})
    config = {
        "global": {"value_range": [-1, 1], "missing_tolerance_pct": 20},
        "per_sensor": {"pressure": {"value_range": [-5, 5]}},
    }
    result = validate(df, {}, config)

    assert result.missing_mask["level"].tolist() == [False, True, False, False]
    assert result.range_mask["level"].tolist() == [False, False, True, False]
    assert not result.range_mask["pressure"].any()
    assert result.constant_sensors == ["status"]
    assert result.missing_tolerance_exceeded == ["level"]
    assert result.quality_score.to_dict() == {"level": 50.0, "status": 100.0, "pressure": 100.0}
    assert result.overall_quality_score == pytest.approx(250 / 3)
    assert all(result.captions.values())


def test_invalid_sensor_override_reports_the_setting():
    with pytest.raises(ValueError, match="value_range for inlet"):
        validate(pd.DataFrame({"inlet": [0.0]}), {}, {"per_sensor": {"inlet": {"value_range": [5, -5]}}})
