from html import escape

import numpy as np
import pandas as pd
import pytest

from src.eda import run_eda, write_eda_html


def test_sensor_statistics_and_captions():
    df = pd.DataFrame({
        "flow": [0, 0, 0, 0, 0, 0, 0, 8],
        "flow_copy": [0, 0, 0, 0, 0, 0, 0, 4],
        "inverse": [0, 0, 0, 0, 0, 0, 0, -2],
        "constant": [1] * 8,
        "no_signal": [np.inf, -np.inf] + [np.nan] * 6,
    })
    labels = pd.Series(["Normal", "attack", " normal ", 1, 0.0, None, "unknown", "Normal"])
    result = run_eda(df, labels, {"dataset_name": "example"})

    assert list(result.descriptive_stats.index) == list(df.columns)
    assert result.descriptive_stats.loc["flow", "mean"] == pytest.approx(1)
    assert result.descriptive_stats.loc["flow", "std"] == pytest.approx(np.std(df["flow"], ddof=1))
    assert result.descriptive_stats.loc["flow", "kurtosis"] == pytest.approx(8)
    assert result.descriptive_stats.loc["no_signal", "count"] == 0
    assert np.isinf(df.at[0, "no_signal"])
    assert result.correlation_matrix.loc["flow", "flow_copy"] == pytest.approx(1)
    assert result.correlation_matrix.loc["flow", "inverse"] == pytest.approx(-1)
    assert result.correlation_matrix.loc["constant"].isna().all()
    assert result.class_distribution == {"normal_count": 4, "attack_count": 2, "attack_pct": pytest.approx(100 / 3)}
    assert set(result.captions) == set(result.figures)
    assert len(result.captions) == 4
    assert all(caption.strip() for caption in result.captions.values())
    assert "flow has the highest standard deviation" in result.captions["descriptive_stats"]
    assert "flow and flow_copy" in result.captions["correlation"]
    assert "flow and inverse" in result.captions["correlation"]
    assert "33.3% (2 of 6 labeled rows)" in result.captions["class_distribution"]
    assert "excludes 2 rows" in result.captions["class_distribution"]
    assert "3 of 4 sensors" in result.captions["distribution"]

    buttons = result.figures["distribution"].layout.updatemenus[0].buttons
    assert {button.label for button in buttons} == {"flow", "flow_copy", "inverse", "constant"}
    for button in buttons:
        histogram, trace_indexes = button.args
        assert list(trace_indexes) == [1]
        assert len(histogram["y"][0]) == 50
        assert np.dot(histogram["y"][0], histogram["width"][0]) == pytest.approx(1)


def test_correlation_sampling_preserves_swat_full_data_and_other_statistics():
    rng = np.random.default_rng(27)
    df = pd.DataFrame(rng.normal(size=(5_100, 3)), columns=["a", "b", "c"])
    wadi = run_eda(df, None, {"dataset_name": "WADI"})
    swat = run_eda(df, None, {"dataset_name": "SWAT_Dataset"})

    pd.testing.assert_frame_equal(wadi.correlation_matrix, df.sample(n=5_000, random_state=0).corr())
    pd.testing.assert_frame_equal(swat.correlation_matrix, df.corr())
    pd.testing.assert_frame_equal(wadi.descriptive_stats, swat.descriptive_stats)
    assert "5,000 of 5,100 rows" in wadi.captions["correlation"]
    assert "all 5,100 rows" in swat.captions["correlation"]


@pytest.mark.parametrize(("attack_count", "severity"), [
    (4, "highly imbalanced"), (5, "moderately imbalanced"),
    (20, "moderately imbalanced"), (21, "balanced by the project"),
])
def test_class_imbalance_cutoffs(attack_count, severity):
    labels = pd.Series([1] * attack_count + [0] * (100 - attack_count))
    result = run_eda(pd.DataFrame(index=labels.index), labels, {})
    assert result.class_distribution["attack_pct"] == attack_count
    assert f"is {severity}" in result.captions["class_distribution"]


@pytest.mark.parametrize("labels", [None, pd.Series([None, "?"])])
def test_unavailable_statistics_and_labels(labels):
    df = pd.DataFrame({"sensor": [np.nan, np.nan]})
    result = run_eda(df, labels, {})
    assert result.class_distribution == {"normal_count": 0, "attack_count": 0, "attack_pct": None}
    assert "No Normal or Attack labels" in result.captions["class_distribution"]
    assert "No distinct sensor pair" in result.captions["correlation"]
    assert all(caption.strip() for caption in result.captions.values())
    assert "No finite readings" in result.figures["distribution"].layout.annotations[0].text


def test_rejects_label_count_mismatch():
    with pytest.raises(ValueError, match="one entry per sensor row"):
        run_eda(pd.DataFrame({"sensor": [1, 2]}), pd.Series(["Normal"]), {})


def test_eda_html_export_keeps_both_datasets_and_escapes_captions(tmp_path):
    df = pd.DataFrame({"flow <A>": [1, 2, 3, 4], "pressure": [4, 3, 2, 1]})
    result = run_eda(df, None, {})
    first = write_eda_html(result, "first dataset", tmp_path)
    second = write_eda_html(result, "second dataset", tmp_path)

    assert set(first.values()).isdisjoint(second.values())
    assert (tmp_path / "plotly.min.js").stat().st_size > 0
    for paths in (first, second):
        assert set(paths) == set(result.figures)
        for name, path in paths.items():
            html = path.read_text(encoding="utf-8")
            assert 'src="plotly.min.js"' in html
            assert "Plotly.newPlot" in html
            assert escape(result.captions[name]) in html
