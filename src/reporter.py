"""Build per-sensor CSV reports and self-contained Plotly dashboards."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader, select_autoescape

from ._files import dataset_slug, write_text
from .drift_detector import _empty_chart, _time_axis
from .eda import render_eda_figure, SENSOR_COLORS
from .evaluator import comparison_row, displayed_methods
from .ingestion import class_names
from .investigation import investigation_data
from .models import DriftResult, EDAResult, EvaluationResult, ValidationResult
from .tuning import TuningResult


_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
_STATISTICS_COLUMNS = (
    ("count", "Valid readings"),
    ("mean", "Mean"),
    ("50%", "Median"),
    ("std", "Std. dev."),
    ("min", "Min"),
    ("25%", "Q1"),
    ("75%", "Q3"),
    ("max", "Max"),
    ("iqr", "IQR"),
    ("skew", "Skewness"),
    ("kurtosis", "Excess kurtosis"),
)


def generate_report(
    eda: EDAResult,
    validation: ValidationResult,
    drift: DriftResult,
    evaluation: EvaluationResult,
    metadata: dict,
    out_dir: str | Path,
    *,
    comparison: pd.DataFrame | None = None,
    config: dict | None = None,
    readings: pd.DataFrame | None = None,
    tuning: TuningResult | str | None = None,
) -> tuple[Path, Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    dataset = metadata["dataset_name"]
    positive = class_names(metadata)[1]
    stem = dataset_slug(dataset)
    csv_path = directory / f"quality_report_{stem}.csv"
    dashboard_path = directory / f"dashboard_{stem}.html"

    cross_chart, cross_caption = _comparison_chart(comparison)
    scatter, scatter_caption = _drift_quality_chart(validation.quality_score, drift.drift_score)
    evaluation_figures = _evaluation_charts(evaluation)
    # Evaluation plots — suppress crossdataset comparison when only one dataset was run
    eval_plots = dict(evaluation_figures)
    eval_captions = dict(evaluation.captions)
    if comparison is not None and len(comparison) >= 2:
        eval_plots["crossdataset"] = cross_chart
        eval_captions["crossdataset"] = cross_caption

    _PLOT_TITLES = {
        # EDA
        "descriptive_stats": "Sensor Variability — Standard Deviation",
        "correlation":        "Pearson Correlation Heatmap",
        "class_distribution": f"{positive} Class Distribution",
        "distribution":       "Skewness & Reading Distributions",
        # Quality
        "missing":      "Missing-Value Heatmap",
        "range":        "Range Violation Rate",
        "quality_score":"Sensor Quality Score",
        "constant":     "Constant-Value Sensor Check",
        # Drift
        "zscore":       "Rolling Z-Score Time-Series",
        "iqr":          "IQR Baseline Envelope",
        "cusum":        "CUSUM Mean-Shift Trajectory",
        "drift_score":  "Drift Score Ranking",
        "scatter":      "Drift and Quality by Sensor",
        # Evaluation
        "confusion":    "Confusion Matrix",
        "methods":      "Detection Performance by Method",
        "timeline":     f"Recorded {positive} Labels and Detection Outcomes",
        "crossdataset": "Cross-Dataset Comparison",
    }
    _SECTION_META = {
        "eda":        ("🔍", "icon-eda",        "Exploratory Data Analysis",
                       "Statistical characterisation of sensor distributions, correlations, and class balance before any detection logic is applied."),
        "quality":    ("✅", "icon-quality",     "Data Quality Validation",
                       _quality_summary(validation)),
        "drift":      ("📈", "icon-drift",       "Statistical Drift Detection",
                       "A sensor's drift score is the percentage of its rows flagged by rolling Z-score, "
                       "IQR, or CUSUM. A reading can remain within its configured quality limits and "
                       "still shift relative to the sensor's baseline."),
        "evaluation": ("🎯", "icon-evaluation",  "Ground-Truth Evaluation",
                       f"Row-level flags are evaluated against recorded {positive.lower()} labels."),
    }

    groups = [
        ("eda",        eda.figures,    eda.captions),
        ("quality",    _quality_charts(validation), validation.captions),
        ("drift",      {**drift.figures, "scatter": scatter}, {**drift.captions, "scatter": scatter_caption}),
        ("evaluation", eval_plots,     eval_captions),
    ]
    embed_library = True
    sections = []
    for anchor, plots, captions in groups:
        icon, icon_class, title, description = _SECTION_META[anchor]
        charts = []
        for name, figure in plots.items():
            options = {
                "full_html": False, "include_plotlyjs": embed_library,
                "config": {"responsive": True, "displaylogo": False}, "div_id": f"plot-{anchor}-{name}",
            }
            html = render_eda_figure(name, figure, **options) if anchor == "eda" else figure.to_html(**options)
            charts.append({
                "html": html,
                "caption": captions[name],
                "plot_title": _PLOT_TITLES.get(name, name.replace("_", " ").title()),
            })
            embed_library = False
        sections.append({
            "anchor": anchor, "title": title, "icon": icon,
            "icon_class": icon_class, "description": description, "charts": charts,
        })

    row = comparison_row(metadata, eda, validation, drift, evaluation)
    overview = {
        "Rows": f"{row['rows']:,}",
        "Sensors": f"{row['sensors']:,}",
        f"{positive}-labeled rows": _number(row["attack_pct"], ".1f", "%"),
        "Mean quality score": _number(row["mean_quality_score"], ".1f", " / 100"),
        "Mean drift score": _number(row["mean_drift_score"], ".1f", " / 100"),
        "Combined F1": _number(row["combined_f1"], ".3f"),
    }
    environment = Environment(loader=FileSystemLoader(_TEMPLATES), autoescape=select_autoescape(default=True))
    template = environment.get_template("dashboard.html.j2")
    investigation = (
        investigation_data(readings, validation, drift, evaluation, config or {})
        if readings is not None else None
    )
    write_text(csv_path, build_quality_report(validation, drift, evaluation).to_csv(index=False))
    write_text(dashboard_path, template.render(
        dataset=dataset, overview=overview, sections=sections, investigation=investigation, tuning=tuning,
        statistics_headers=[heading for _, heading in _STATISTICS_COLUMNS],
        statistics_rows=_statistics_rows(eda.descriptive_stats),
        statistics_plot=_statistics_plot_data(readings, eda.descriptive_stats),
    ))
    return csv_path, dashboard_path


def _statistics_rows(descriptive_stats: pd.DataFrame) -> list[tuple[str, list[str]]]:
    columns = [column for column, _ in _STATISTICS_COLUMNS]
    stats = descriptive_stats.reindex(columns=columns)
    stats["iqr"] = stats["75%"] - stats["25%"]

    rows = []
    for sensor, count, *values in stats.itertuples():
        formatted_count = f"{count:,.0f}" if pd.notna(count) else "N/A"
        formatted_values = [f"{value:.6g}" if pd.notna(value) and np.isfinite(value) else "N/A"
                            for value in values]
        rows.append((str(sensor), [formatted_count, *formatted_values]))
    return rows


def _statistics_plot_data(readings: pd.DataFrame | None, descriptive_stats: pd.DataFrame) -> list[dict]:
    if readings is None:
        return []

    distributions = []
    for sensor, series in readings.items():
        values = series.to_numpy(dtype=float, na_value=np.nan)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        median = float(descriptive_stats.at[sensor, "50%"])
        constant = bool(values.min() == values.max())
        bins = 1 if constant else min(12, int(np.ceil(np.sqrt(len(values)))))
        counts, edges = np.histogram(values, bins=bins)
        distributions.append({
            "sensor": str(sensor), "counts": counts.tolist(), "edges": edges.tolist(),
            "median": median, "constant": constant,
        })
    return distributions


def build_quality_report(
    validation: ValidationResult,
    drift: DriftResult,
    evaluation: EvaluationResult,
) -> pd.DataFrame:
    flags = validation.missing_mask | validation.range_mask | drift.zscore_flags | drift.iqr_flags | drift.cusum_flags
    overlap = flags.loc[evaluation.actual_attack.fillna(False)].any()
    report = pd.DataFrame({
        "quality_score": validation.quality_score,
        "drift_score": drift.drift_score,
        "missing_rate_pct": validation.missing_mask.mean().mul(100),
        "range_violation_count": validation.range_mask.sum(),
        "zscore_flag_count": drift.zscore_flags.sum(),
        "iqr_flag_count": drift.iqr_flags.sum(),
        "cusum_flag_count": drift.cusum_flags.sum(),
        "detection_overlap": overlap.map({True: "Y", False: "N"}),
    })
    if not evaluation.actual_attack.notna().any():
        report["detection_overlap"] = pd.NA
    return report.rename_axis("sensor").reset_index()


def _quality_summary(result: ValidationResult) -> str:
    if result.missing_mask.empty:
        return "No sensor readings were available for the quality checks."
    rows, sensors = result.missing_mask.shape
    return (
        f"Across {rows:,} rows and {sensors:,} sensors, the checks found "
        f"{int(result.missing_mask.sum().sum()):,} missing readings, "
        f"{int(result.range_mask.sum().sum()):,} out-of-range readings, "
        f"and {len(result.constant_sensors):,} constant sensors."
        " Each sensor's quality score is the percentage of readings present and within "
        "its configured limits. Mean quality averages those sensor scores."
    )


def _missing_chart(missing: pd.DataFrame) -> go.Figure:
    displayed = missing
    if len(missing) > 2_000:
        width = int(np.ceil(len(missing) / 2_000))
        offsets = np.arange(len(missing)) // width
        displayed = missing.groupby(offsets, sort=False).any()
        displayed.index = missing.index[::width]
    missing_plot = go.Figure(go.Heatmap(
        x=displayed.index.tolist(), y=displayed.columns.tolist(), z=displayed.T.to_numpy(dtype=np.uint8),
        zmin=0, zmax=1, colorscale=[[0, "#e7eef0"], [1, "#ac4d24"]],
        colorbar={"tickvals": [0, 1], "ticktext": ["Present", "Missing"]},
        hovertemplate="%{y}<br>%{x}<br>Missing = %{z}<extra></extra>",
    ))
    missing_title = "Missing readings by sensor" if displayed is missing else "Missing readings by sensor and row group"
    missing_plot.update_layout(title=missing_title, xaxis_title=_time_axis(missing.index), height=500)
    missing_plot.update_yaxes(type="category", nticks=15, autorange="reversed", automargin=True)
    return missing_plot


def _quality_charts(result: ValidationResult) -> dict[str, go.Figure]:
    charts = {}
    if result.missing_mask.any().any():
        charts["missing"] = _missing_chart(result.missing_mask)
    if result.range_mask.any().any():
        rates = result.range_mask.mean().mul(100)
        charts["range"] = _sensor_bar(rates[rates.gt(0)], "Sensors with range violations", "Rows outside range (%)")
    if result.quality_score.nunique() > 1:
        charts["quality_score"] = _sensor_bar(result.quality_score, "Sensor quality score", "Score out of 100")
    if result.constant_sensors:
        constant = go.Figure(go.Table(
            header={"values": ["Sensor", "Distinct finite readings"], "align": "left"},
            cells={"values": [result.constant_sensors, [1] * len(result.constant_sensors)], "align": "left"},
        ))
        constant.update_layout(title="Constant sensors", height=min(420, max(220, 112 + 24 * len(result.constant_sensors))))
        charts["constant"] = constant
    return charts


def _sensor_bar(values: pd.Series, title: str, metric: str) -> go.Figure:
    values = values.dropna().sort_values(ascending=False, kind="stable")
    colours = [SENSOR_COLORS[i % len(SENSOR_COLORS)] for i in range(len(values))]
    figure = go.Figure(go.Bar(x=values.index.tolist(), y=values, marker_color=colours))
    figure.update_layout(title=title, yaxis_title=metric, height=420)
    figure.update_xaxes(type="category", tickangle=-55, nticks=20, automargin=True)
    figure.update_yaxes(range=[0, 105])
    if values.empty:
        _empty_chart(figure, "No sensor measurements are available.")
    return figure


def _drift_quality_chart(quality: pd.Series, drift: pd.Series) -> tuple[go.Figure, str]:
    scores = pd.concat({"Quality": quality, "Drift": drift}, axis=1).dropna()
    scores = scores.sort_values("Drift", ascending=False, kind="stable")
    fig = go.Figure()
    if scores.empty:
        _empty_chart(fig, "No paired quality and drift scores are available.")
        return fig, "No sensor had both a quality score and a drift score."

    positions = list(range(len(scores)))
    for metric, color in (("Quality", "#167568"), ("Drift", "#a54819")):
        fig.add_bar(
            name=metric, orientation="h", y=positions, x=scores[metric].tolist(),
            marker_color=color, text=scores[metric].map("{:.1f}".format).tolist(),
            textposition="auto", customdata=scores.index.tolist(),
            hovertemplate=f"%{{customdata}}<br>{metric} %{{x:.1f}} / 100<extra></extra>",
        )
    page_size = 12
    visible = min(len(scores), page_size)
    fig.update_layout(
        barmode="group", height=200 + 48 * visible, bargap=0.25,
        legend={"orientation": "h", "y": 1.04, "yanchor": "bottom"},
        margin={"l": 20, "r": 20, "t": 70, "b": 55},
        xaxis={"range": [0, 105], "title": "Score out of 100"},
        yaxis={"range": [visible - 0.5, -0.5], "tickmode": "array", "tickvals": positions,
               "ticktext": scores.index.tolist(), "automargin": True},
    )
    if len(scores) > page_size:
        buttons = []
        for start in range(0, len(scores), page_size):
            end = min(start + page_size, len(scores))
            buttons.append(dict(label=f"Ranks {start+1}–{end}", method="relayout",
                                args=[{"yaxis.range": [end - 0.5, start - 0.5]}]))
        fig.update_layout(updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.04, yanchor="bottom")])
    leader = scores.index[0]
    priority = int((scores["Quality"].lt(80) & scores["Drift"].gt(50)).sum())
    caption = (f"{leader} had the highest drift score, with {scores.iloc[0]['Drift']:.1f}% of rows flagged. "
               f"Its quality score was {scores.iloc[0]['Quality']:.1f}/100. "
               f"{priority:,} of {len(scores):,} sensors had quality below 80 and drift above 50.")
    return fig, caption


def _method_chart(result: EvaluationResult) -> go.Figure:
    known = result.actual_attack.notna()
    if not known.any():
        fig = go.Figure()
        _empty_chart(fig, "Ground-truth labels are unavailable.")
        return fig
    truth = result.actual_attack[known].astype(bool)
    flags = result.row_flags.loc[known]

    # Build rows — exclude quality method when it flagged nothing (all-zero row is misleading)
    rows = displayed_methods(flags)
    if "quality" in rows and not flags["quality"].any():
        del rows["quality"]

    metrics = ["Precision", "Recall", "F1"]
    values, details, texts = [], [], []
    for method in rows:
        predicted = flags[method]
        hits = int((truth & predicted).sum())
        false_alarms = int((~truth & predicted).sum())
        misses = int((truth & ~predicted).sum())
        scores = [
            result.precision[method] if predicted.any() else None,
            result.recall[method] if truth.any() else None,
            result.f1[method] if truth.any() or predicted.any() else None,
        ]
        values.append(scores)
        texts.append(["N/A" if v is None else f"{v:.1%}" for v in scores])
        details.append([[hits, false_alarms, misses]] * len(scores))

    # Vibrant diverging colourscale: red (low) → yellow (mid) → green (high)
    colorscale = [
        [0.0,  "#ef4444"],   # red   — poor
        [0.3,  "#f97316"],   # orange
        [0.5,  "#fbbf24"],   # amber — moderate
        [0.7,  "#84cc16"],   # lime
        [1.0,  "#16a34a"],   # green — excellent
    ]
    fig = go.Figure(go.Heatmap(
        x=metrics, y=list(rows.values()), z=values, zmin=0, zmax=1,
        text=texts, texttemplate="<b>%{text}</b>",
        customdata=details, xgap=4, ygap=4,
        colorscale=colorscale,
        colorbar=dict(title="Score", tickvals=[0, 0.5, 1], ticktext=["0%", "50%", "100%"],
                      thickness=12, len=0.8),
        hovertemplate=(
            "<b>%{y}</b> — %{x}<br>"
            "Score: %{text}<br>"
            "Detected: %{customdata[0]} · False alarms: %{customdata[1]} · Missed: %{customdata[2]}"
            "<extra></extra>"
        ),
    ))
    fig.update_yaxes(autorange="reversed", automargin=True, tickfont={"size": 12})
    fig.update_xaxes(side="top", fixedrange=True, tickfont={"size": 12, "color": "#1e3a52"})
    fig.update_layout(
        height=140 + 56 * len(rows),
        margin=dict(t=55, b=30, l=15, r=90),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
        title=dict(text="Detection performance — precision, recall & F1 per method",
                   font=dict(size=13)),
    )
    return fig


def _outcome_timeline(result: EvaluationResult) -> go.Figure:
    actual = result.actual_attack
    fig = go.Figure()
    if actual.empty:
        _empty_chart(fig, "No rows are available to plot.")
        return fig

    normal, positive = result.confusion_matrix.index
    flagged = result.row_flags["combined"].to_numpy(dtype=bool)
    known = actual.notna().to_numpy()
    event = actual.fillna(False).to_numpy(dtype=bool)
    outcomes = [
        (f"Detected {positive.lower()}", known & event & flagged, "#167568"),
        ("False alarm", known & ~event & flagged, "#c25b1a"),
        (f"Missed {positive.lower()}", known & event & ~flagged, "#913968"),
        ("Correctly clear", known & ~event & ~flagged, "#9aa8b8"),
        ("Unlabeled · flagged", ~known & flagged, "#5269a0"),
        ("Unlabeled · clear", ~known & ~flagged, "#d9d2e1"),
    ]

    row_count = len(actual)
    target = max(1, row_count / 30)
    magnitude = 10 ** int(np.floor(np.log10(target)))
    width = next(step * magnitude for step in (1, 2, 5, 10) if step * magnitude >= target)
    starts = np.arange(0, row_count, width)
    ends = np.minimum(starts + width, row_count)
    centers = ((starts + ends - 1) / 2).tolist()
    source_labels = actual.index.astype(str).tolist()
    ranges = [f"{source_labels[start]} – {source_labels[end-1]}" for start, end in zip(starts, ends)]

    outcome_text = np.empty(row_count, dtype=object)
    for name, mask, color in outcomes:
        outcome_text[mask] = name
        if not mask.any():
            continue
        counts = np.add.reduceat(mask.astype(int), starts)
        fig.add_bar(x=centers, y=counts.tolist(), width=((ends - starts) * 0.9).tolist(),
                    customdata=ranges, name=name, marker_color=color,
                    hovertemplate="%{customdata}<br>" + name + " · %{y} rows<extra></extra>")

    bar_count = len(fig.data)
    recorded = np.where(known, np.where(event, positive, normal), "Unlabeled")
    detected = np.where(flagged, "Flagged", "Clear")
    fig.add_heatmap(
        visible=False, x=list(range(row_count)), y=["Detector", "Recorded label"],
        z=[np.where(flagged, 2, 0).tolist(), np.where(known, event.astype(int), 3).tolist()],
        zmin=0, zmax=3, colorscale=[[0, "#e0e7eb"], [1/3, "#167568"], [2/3, "#3863a0"], [1, "#aba9b7"]],
        ygap=10, showscale=False, text=[detected.tolist(), recorded.tolist()],
        customdata=[list(zip(source_labels, outcome_text))] * 2,
        hovertemplate="%{customdata[0]} · %{y} %{text}<br>%{customdata[1]}<extra></extra>",
    )
    ticks = np.unique(np.linspace(0, row_count - 1, min(row_count, 5)).astype(int))
    overview_axis = dict(type="linear", title="Rows", autorange=True, rangemode="tozero", automargin=True)
    detail_axis = dict(type="category", title="", autorange=True, automargin=True,
                       tickmode="array", tickvals=["Detector", "Recorded label"],
                       ticktext=["Blue = flagged", f"Teal = {positive.lower()}"])
    fig.update_layout(
        height=435, barmode="stack", margin=dict(l=20, r=20, t=75, b=35),
        xaxis=dict(title=actual.index.name or _time_axis(actual.index), tickmode="array",
                   tickvals=ticks.tolist(), ticktext=[source_labels[tick] for tick in ticks], automargin=True),
        yaxis=overview_axis, legend=dict(orientation="h", y=-0.25),
        updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", y=1.04, yanchor="bottom", buttons=[
            dict(label=f"Counts per {width} row" + ("s" if width != 1 else ""), method="update",
                 args=[{"visible": [True] * bar_count + [False]}, {"yaxis": overview_axis, "showlegend": True}]),
            dict(label="Individual rows", method="update",
                 args=[{"visible": [False] * bar_count + [True]}, {"yaxis": detail_axis, "showlegend": False}]),
        ])],
    )
    return fig


def _evaluation_charts(result: EvaluationResult) -> dict[str, go.Figure]:
    matrix = result.confusion_matrix
    confusion = go.Figure()
    if result.actual_attack.notna().any():
        confusion.add_heatmap(x=["Clear", "Flagged"], y=matrix.index.tolist(), z=matrix.to_numpy(),
                              texttemplate="%{z}", colorscale="Blues", showscale=False)
    else:
        _empty_chart(confusion, "Ground-truth labels are unavailable.")
    confusion.update_layout(title="Combined detector confusion matrix", xaxis_title="Detector decision", yaxis_title="Recorded label")
    confusion.update_yaxes(autorange="reversed")
    return {"confusion": confusion, "methods": _method_chart(result), "timeline": _outcome_timeline(result)}


def _comparison_chart(comparison: pd.DataFrame | None) -> tuple[go.Figure, str]:
    figure = go.Figure()
    figure.update_layout(title="Dataset comparison", yaxis_title="Score or percentage", barmode="group")
    figure.update_yaxes(range=[0, 105])
    if comparison is None or len(comparison) < 2:
        message = "Run the pipeline with at least two datasets for a side-by-side comparison."
        _empty_chart(figure, message)
        return figure, message

    for column, label, multiplier in (
        ("mean_quality_score", "Mean quality", 1), ("mean_drift_score", "Mean drift", 1),
        ("attack_pct", "Positive-label share (%)", 1), ("combined_f1", "Combined F1 × 100", 100),
    ):
        values = pd.to_numeric(comparison[column], errors="coerce") * multiplier
        figure.add_bar(x=comparison["dataset"], y=values, name=label)
    summaries = []
    for row in comparison.itertuples(index=False):
        summaries.append(
            f"{row.dataset} has {row.sensors:,} sensors, mean quality {_number(row.mean_quality_score, '.1f')}, "
            f"mean drift {_number(row.mean_drift_score, '.1f')}, and combined F1 {_number(row.combined_f1, '.3f')}."
        )
    return figure, " ".join(summaries)


def _number(value, spec: str, suffix: str = "") -> str:
    return f"{value:{spec}}{suffix}" if pd.notna(value) else "Unavailable"
