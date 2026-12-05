"""Describe ingested sensor data and export interactive EDA figures."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from ._files import dataset_slug, write_text
from .ingestion import class_names
from .models import ClassDistribution, EDAResult


_CORRELATION_MAX_ROWS = 5_000
_HISTOGRAM_BINS = 50
# Distinct per-sensor colour palette — shared with reporter.py
SENSOR_COLORS = [
    "#2563eb", "#0d9488", "#7c3aed", "#ea580c", "#16a34a",
    "#db2777", "#0891b2", "#b45309", "#4f46e5", "#15803d",
]
_LABELS = {
    "normal": "normal", "0": "normal", "0.0": "normal", "false": "normal",
    "attack": "attack", "1": "attack", "1.0": "attack", "true": "attack",
}
_DESCRIBE_COLUMNS = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
_PLOT_NAMES = ("descriptive_stats", "correlation", "class_distribution", "distribution")
_HISTOGRAM_SELECTOR_SCRIPT = """
const plot = document.getElementById('{plot_id}');
const menu = plot.layout.updatemenus[0];
const label = document.createElement('label');
label.className = 'histogram-selector';
label.style.cssText = 'display:block;padding:.6rem 1rem 0;font:inherit';
label.append(document.createTextNode('Histogram sensor '));
const select = document.createElement('select');
select.style.cssText = 'max-width:100%;font:inherit';
menu.buttons.forEach((button, index) => {
    select.add(new Option(button.label, index, false, index === menu.active));
});
select.addEventListener('change', () => {
    const button = menu.buttons[Number(select.value)];
    Plotly.restyle(plot, button.args[0], button.args[1]);
});
label.append(select);
plot.before(label);
"""


def run_eda(df: pd.DataFrame, labels: pd.Series | None, metadata: dict) -> EDAResult:
    """Analyze the sensor-only frame and optional labels returned by ingestion.

    Non-finite readings are treated as missing in the calculations. Attack share
    uses recognized labels as its denominator and is undefined when there are none.
    Only the Pearson matrix may be sampled. Call write_eda_html to export figures.
    """
    if labels is not None and len(labels) != len(df):
        raise ValueError("Labels must have one entry per sensor row.")

    sensors = df.astype(float).replace([np.inf, -np.inf], np.nan)
    stats = sensors.describe().T if len(sensors.columns) else pd.DataFrame(columns=_DESCRIBE_COLUMNS)
    stats["skew"] = sensors.skew()
    stats["kurtosis"] = sensors.kurtosis()

    correlation_input = sensors
    dataset_name = str(metadata.get("dataset_name", "")).casefold()
    if len(sensors) > _CORRELATION_MAX_ROWS and dataset_name not in {"swat", "swat_dataset"}:
        correlation_input = sensors.sample(n=_CORRELATION_MAX_ROWS, random_state=0)
    correlation = correlation_input.corr(method="pearson")
    classes = _count_labels(labels)

    captions = {
        "descriptive_stats": _make_caption("descriptive_stats", stats),
        "correlation": _make_caption("correlation", (correlation, len(correlation_input), len(df))),
        "class_distribution": _make_caption("class_distribution", (classes, len(df)), class_names(metadata)),
        "distribution": _make_caption("distribution", stats),
    }
    figures = _make_figures(sensors, stats, correlation, classes, class_names(metadata))
    return EDAResult(stats, correlation, classes, captions, figures)


def normalize_labels(labels: pd.Series) -> pd.Series:
    """Return normal/attack strings and preserve unknown labels as missing."""
    return labels.astype("string").str.strip().str.casefold().map(_LABELS)


def _count_labels(labels: pd.Series | None) -> ClassDistribution:
    if labels is None:
        return {"normal_count": 0, "attack_count": 0, "attack_pct": None}
    counts = normalize_labels(labels).value_counts()
    normal = int(counts.get("normal", 0))
    attack = int(counts.get("attack", 0))
    known = normal + attack
    return {"normal_count": normal, "attack_count": attack, "attack_pct": 100 * attack / known if known else None}


def _make_caption(stat_name: str, data, names=("Normal", "Attack")) -> str:
    if stat_name == "descriptive_stats":
        summaries = []
        for column, description in (
            ("std", "highest standard deviation"),
            ("skew", "largest absolute skewness"),
            ("kurtosis", "highest excess kurtosis"),
        ):
            values = data[column].dropna()
            if not values.empty:
                sensor = values.abs().idxmax() if column == "skew" else values.idxmax()
                summaries.append(f"{sensor} has the {description} ({values.at[sensor]:.3f}).")
        return " ".join(summaries) or "No sensor had enough finite readings for these summary statistics."

    if stat_name == "correlation":
        matrix, used_rows, total_rows = data
        scope = (
            f"Pearson correlations use a sample of {used_rows:,} of {total_rows:,} rows."
            if used_rows < total_rows else f"Pearson correlations use all {used_rows:,} rows."
        )
        return f"{scope} {_describe_correlation_pairs(matrix)}"

    if stat_name == "class_distribution":
        classes, total_rows = data
        pct = classes["attack_pct"]
        if pct is None:
            return f"No {names[0]} or {names[1]} labels were available across {total_rows:,} rows."
        attack = classes["attack_count"]
        known = classes["normal_count"] + attack
        if pct < 5:
            severity = "highly imbalanced"
        elif pct <= 20:
            severity = "moderately imbalanced"
        else:
            severity = f"balanced by the project’s {names[1].lower()}-share threshold"
        caption = (
            f"{names[1]} labels account for {pct:.1f}% ({attack:,} of {known:,} labeled rows). "
            f"The class mix is {severity}."
        )
        if known < total_rows:
            caption += f" The share excludes {total_rows - known:,} rows with missing or unrecognized labels."
        return caption

    if stat_name == "distribution":
        total = int(data["count"].gt(0).sum())   # sensors with at least one finite reading
        n_skewed = int(data["skew"].abs().gt(1).sum())
        n_heavy_tails = int(data["kurtosis"].gt(3).sum())
        return (
            f"{n_skewed:,} of {total:,} sensors have |skewness| above 1. "
            f"{n_heavy_tails:,} of {total:,} sensors have excess kurtosis above 3. "
            f"The histogram shows probability density in {_HISTOGRAM_BINS} bins for the selected sensor."
        )

    raise ValueError(f"Unknown EDA plot: {stat_name}")


def _describe_correlation_pairs(matrix: pd.DataFrame) -> str:
    row, col = np.triu_indices(len(matrix), k=1)
    pairs = matrix.to_numpy()[row, col]
    if not np.isfinite(pairs).any():
        return "No distinct sensor pair had a defined correlation."

    strongest_positive = int(np.nanargmax(pairs))
    strongest_negative = int(np.nanargmin(pairs))
    summaries = []
    for index, sign, direction in (
        (strongest_positive, 1, "move together"),
        (strongest_negative, -1, "move in opposite directions"),
    ):
        coefficient = pairs[index]
        label = "positive" if sign == 1 else "negative"
        if coefficient * sign > 0:
            first, second = matrix.index[row[index]], matrix.columns[col[index]]
            summaries.append(
                f"{first} and {second} {direction} with the strongest {label} correlation (r = {coefficient:.2f})."
            )
        else:
            summaries.append(f"No distinct sensor pair had a {label} correlation.")
    return " ".join(summaries)


def _make_figures(
    sensors: pd.DataFrame, stats: pd.DataFrame, correlation: pd.DataFrame, classes: ClassDistribution, names
) -> dict[str, go.Figure]:
    std = stats["std"].dropna().sort_values(ascending=False, kind="stable")
    var_colors = [SENSOR_COLORS[i % len(SENSOR_COLORS)] for i in range(len(std))]
    variation = go.Figure(go.Bar(x=std.index.tolist(), y=std.tolist(), marker_color=var_colors))
    variation.update_layout(title="Sensor variability", xaxis_title="Sensor", yaxis_title="Sample standard deviation")
    variation.update_xaxes(type="category", tickangle=-55, automargin=True, nticks=20)

    heatmap = go.Figure(go.Heatmap(
        x=correlation.columns.tolist(), y=correlation.index.tolist(), z=correlation.to_numpy(),
        zmin=-1, zmax=1, colorscale="RdBu", colorbar={"title": "Pearson r"},
        hoverongaps=False, hovertemplate="%{x} and %{y}<br>Pearson r = %{z:.3f}<extra></extra>",
    ))
    heatmap.update_layout(title="Pearson correlation between sensors", height=650)
    heatmap.update_xaxes(type="category", tickangle=-55, automargin=True, nticks=16)
    heatmap.update_yaxes(type="category", autorange="reversed", automargin=True, nticks=20)

    counts = [classes["normal_count"], classes["attack_count"]]
    classes_plot = go.Figure(go.Bar(
        x=list(names), y=counts, text=counts, textposition="auto",
        marker_color=["#27648a", "#ac4d24"],
    ))
    classes_plot.update_layout(title="Ground-truth class distribution", yaxis_title="Labeled rows")

    for figure, has_data, message in (
        (variation, not std.empty, "No standard deviations are available."),
        (heatmap, bool(correlation.notna().to_numpy().any()), "No correlations are available."),
        (classes_plot, classes["attack_pct"] is not None, "No recognized labels are available."),
    ):
        if not has_data:
            figure.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", text=message, showarrow=False)

    return {
        "descriptive_stats": variation,
        "correlation": heatmap,
        "class_distribution": classes_plot,
        "distribution": _make_distribution_figure(sensors, stats["skew"].dropna()),
    }


def _make_distribution_figure(sensors: pd.DataFrame, skew: pd.Series) -> go.Figure:
    figure = make_subplots(rows=2, cols=1, vertical_spacing=0.25)
    ordered_skew = skew.sort_values(key=lambda values: values.abs(), ascending=False, kind="stable")
    skew_colors = [SENSOR_COLORS[i % len(SENSOR_COLORS)] for i in range(len(ordered_skew))]
    figure.add_trace(go.Bar(x=ordered_skew.index.tolist(), y=ordered_skew.tolist(), marker_color=skew_colors), row=1, col=1)
    figure.add_hline(y=1, line_dash="dot", line_color="#666", row=1, col=1)
    figure.add_hline(y=-1, line_dash="dot", line_color="#666", row=1, col=1)
    figure.update_xaxes(type="category", tickangle=-55, automargin=True, nticks=20, row=1, col=1)
    figure.update_yaxes(title_text="Skewness", row=1, col=1)
    figure.update_xaxes(title_text="Sensor reading", row=2, col=1)
    figure.update_yaxes(title_text="Probability density", row=2, col=1)
    figure.update_layout(title="Sensor skewness and reading distributions", height=750, showlegend=False)

    histograms = {}
    for sensor, series in sensors.items():
        values = series.dropna().to_numpy()
        if len(values) == 0:
            continue
        density, edges = np.histogram(values, bins=_HISTOGRAM_BINS, density=True)
        widths = np.diff(edges)
        histograms[sensor] = {
            "x": (edges[:-1] + widths / 2).tolist(), "y": density.tolist(), "width": widths.tolist(),
            "customdata": np.column_stack([edges[:-1], edges[1:]]).tolist(), "name": str(sensor),
        }

    if not histograms:
        figure.add_annotation(x=0.5, y=0.5, xref="x2 domain", yref="y2 domain",
                              text="No finite readings are available for a histogram.", showarrow=False)
        return figure

    initial = ordered_skew.index[0] if not ordered_skew.empty else next(iter(histograms))
    figure.add_trace(go.Bar(
        **histograms[initial], marker_color="#347e70",
        hovertemplate="%{customdata[0]:.4g} to %{customdata[1]:.4g}<br>Density = %{y:.4g}<extra>%{fullData.name}</extra>",
    ), row=2, col=1)
    buttons = [
        {"label": str(sensor), "method": "restyle", "args": [{key: [value] for key, value in histogram.items()}, [1]]}
        for sensor, histogram in histograms.items()
    ]
    figure.update_layout(updatemenus=[{
        "buttons": buttons, "active": list(histograms).index(initial),
        "x": 1, "xanchor": "right", "y": 0.44, "yanchor": "bottom",
    }])
    return figure


def write_eda_html(result: EDAResult, dataset_name: str, output_dir: str | Path = "output/eda") -> dict[str, Path]:
    """Write embeddable plots and one shared local Plotly bundle for offline use."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    slug = dataset_slug(dataset_name)
    write_text(directory / "plotly.min.js", get_plotlyjs())

    paths = {}
    for name in _PLOT_NAMES:
        chart = render_eda_figure(
            name, result.figures[name],
            full_html=False, include_plotlyjs="directory", config={"responsive": True}
        )
        caption = escape(result.captions[name])
        path = directory / f"{slug}_{name}.html"
        write_text(
            path,
            f'{chart}\n<div class="plot-caption" style="font-size:.9em;color:#555;'
            f'border-left:3px solid #27648a;padding-left:8px;margin-top:4px">'
            f"<strong>Insight</strong> <em>{caption}</em></div>\n",
        )
        paths[name] = path
    return paths


def render_eda_figure(name: str, figure: go.Figure, **options) -> str:
    """Render EDA HTML with a native selector for long sensor lists."""
    if name == "distribution" and figure.layout.updatemenus:
        figure = go.Figure(figure)
        figure.layout.updatemenus[0].visible = False
        return figure.to_html(post_script=_HISTOGRAM_SELECTOR_SCRIPT, **options)
    return figure.to_html(**options)


def _main() -> None:
    from .ingestion import load_sensor_file

    parser = argparse.ArgumentParser(description="Run exploratory data analysis on a sensor file.")
    parser.add_argument("--input", type=Path, required=True, help="CSV or Excel sensor file")
    parser.add_argument("--output-dir", type=Path, default=Path("output/eda"), help="Directory for EDA HTML snippets")
    args = parser.parse_args()
    sensors, labels, metadata = load_sensor_file(args.input)
    result = run_eda(sensors, labels, metadata)
    paths = write_eda_html(result, metadata["dataset_name"], args.output_dir)
    print(f"{metadata['dataset_name']}: {len(sensors):,} rows, {len(sensors.columns):,} sensors, {len(paths)} figures")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    _main()
