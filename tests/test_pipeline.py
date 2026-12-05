import csv
import json

import pandas as pd

from src.pipeline import run_pipeline


def test_pipeline_exports_reports_and_comparison(tmp_path):
    first = tmp_path / "Plant A.csv"
    second = tmp_path / "Plant B.csv"
    pd.DataFrame({"sensor": [0, 0, 2, 0], "Normal/Attack": ["Normal", "Normal", "Attack", "Normal"]}).to_csv(first, index=False)
    pd.DataFrame({"sensor": [1, 1, 1, 1]}).to_csv(second, index=False)
    output = tmp_path / "reports"

    summary = run_pipeline([first, second], output)

    assert summary["dataset"].tolist() == ["Plant A", "Plant B"]
    assert summary.loc[0, "attack_pct"] == 25
    assert pd.isna(summary.loc[1, "attack_pct"])
    with (output / "dataset_comparison.csv").open(encoding="utf-8", newline="") as comparison_file:
        assert len(list(csv.reader(comparison_file))) == 3
    dashboard = (output / "dashboard_Plant_A.html").read_text(encoding="utf-8")
    assert 'id="plot-quality-' not in dashboard
    assert "0 missing readings, 0 out-of-range readings, and 0 constant sensors" in dashboard
    other = (output / "dashboard_Plant_B.html").read_text(encoding="utf-8")
    assert 'id="plot-quality-constant"' in other
    assert 'id="plot-evaluation-crossdataset"' in dashboard
    assert 'id="sensor-investigation"' in dashboard
    assert 'id="inspection-data"' in dashboard
    statistics = dashboard.split('<section id="statistics">', 1)[1].split("</section>", 1)[0]
    assert '<th scope="row">sensor</th>' in statistics
    assert '<td>0.5</td>' in statistics
    assert '<th scope="col">Excess kurtosis</th>' in statistics
    payload = statistics.split('id="statistics-plot-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload) == [
        {"sensor": "sensor", "counts": [3, 1], "edges": [0, 1, 2], "median": 0, "constant": False}
    ]
    assert '<script src=' not in dashboard
    report = pd.read_csv(output / "quality_report_Plant_A.csv")
    assert report["sensor"].tolist() == ["sensor"]
    assert len(list((output / "eda").glob("*.html"))) == 8
