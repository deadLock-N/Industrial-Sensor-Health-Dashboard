"""Unsupervised drift detection using rolling Z-score, IQR and CUSUM."""

from collections import defaultdict
from math import ceil

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from .eda import SENSOR_COLORS
from .models import DriftDiagnostics, DriftResult
from .thresholds import resolve_thresholds


def detect_drift(
    df: pd.DataFrame, metadata: dict, config: dict, *,
    reference_rows: int | None = None, build_figures: bool = True,
) -> DriftResult:
    """Use the configured prefix for IQR and prior rows for rolling statistics."""
    readings = df.replace([np.inf, -np.inf], np.nan)
    reference = readings if reference_rows is None else readings.iloc[:reference_rows]
    dynamic = reference.nunique().gt(1)
    sensor_cols = list(readings.columns)

    settings = resolve_thresholds(config, sensor_cols)
    groups = defaultdict(list)
    for sensor, limits in settings.items():
        if dynamic.at[sensor]:
            groups[limits].append(sensor)

    z_flags = pd.DataFrame(False, index=df.index, columns=sensor_cols)
    iqr_flags = z_flags.copy()
    cusum_flags = z_flags.copy()
    z_scores = pd.DataFrame(np.nan, index=df.index, columns=sensor_cols)
    cusum_scores = z_scores.copy()
    cusum_thresholds = z_scores.copy()
    envelope = pd.DataFrame(np.nan, index=sensor_cols, columns=["q1", "q3", "lower", "upper"])

    for limits, sensors in groups.items():
        group = readings[sensors]
        prior = group.shift(1).rolling(limits.zscore_window)
        mean, std = prior.mean(), prior.std()
        deviation = group - mean
        zscore = deviation.div(std.where(std.gt(0)))
        changed_after_constant_window = std.eq(0) & deviation.notna() & deviation.ne(0)
        z_scores[sensors] = zscore.mask(changed_after_constant_window, np.sign(deviation) * limits.zscore_threshold)
        z_flags[sensors] = zscore.abs().gt(limits.zscore_threshold) | changed_after_constant_window

        baseline_rows = ceil(len(reference) * limits.iqr_baseline_pct / 100)
        baseline = group.iloc[:baseline_rows]
        q1, q3 = baseline.quantile(0.25), baseline.quantile(0.75)
        padding = (q3 - q1) * limits.iqr_multiplier
        lower, upper = q1 - padding, q3 + padding
        envelope.loc[sensors, "q1"] = q1
        envelope.loc[sensors, "q3"] = q3
        envelope.loc[sensors, "lower"] = lower
        envelope.loc[sensors, "upper"] = upper
        outside = group.lt(lower, axis="columns") | group.gt(upper, axis="columns")
        outside.iloc[:baseline_rows] = False
        iqr_flags[sensors] = outside

        cumulative = deviation.cumsum()
        threshold = std * limits.cusum_sensitivity
        cusum_scores[sensors] = cumulative
        cusum_thresholds[sensors] = threshold
        cusum_flags[sensors] = cumulative.abs().gt(threshold)

    ranked = (z_flags | iqr_flags | cusum_flags).mean().mul(100)
    top = ranked.dropna().sort_values(ascending=False, kind="stable").head(10).index.tolist()
    if not build_figures:
        return DriftResult(z_flags, iqr_flags, cusum_flags, ranked, top, {})
    z_limits = pd.Series({sensor: limits.zscore_threshold for sensor, limits in settings.items()}, dtype=float)
    captions = {
        "zscore": _flags_caption(z_flags, "rolling Z-score"),
        "iqr": _flags_caption(iqr_flags, "the baseline IQR envelope"),
        "cusum": _flags_caption(cusum_flags, "CUSUM"),
        "drift_score": (
            f"Mean drift score is {ranked.mean():.1f} out of 100. "
            f"{int(ranked.gt(50).sum()):,} sensors were flagged on more than half their rows."
            if ranked.notna().any() else "Drift scores require at least one sensor and one row."
        ),
    }
    figures = {
        "zscore": _trajectory(z_scores, z_flags, z_limits, "Rolling Z-score", "Standard deviations"),
        "iqr": _envelope_figure(readings, iqr_flags, envelope),
        "cusum": _trajectory(cusum_scores, cusum_flags, cusum_thresholds, "CUSUM trajectory", "Cumulative deviation"),
        "drift_score": _ranking_figure(ranked),
    }
    diagnostics = DriftDiagnostics(z_scores, z_limits, envelope, cusum_scores, cusum_thresholds)
    return DriftResult(z_flags, iqr_flags, cusum_flags, ranked, top, captions, figures, diagnostics)


def _flags_caption(flags: pd.DataFrame, method: str) -> str:
    counts = flags.sum()
    hit = counts[counts.gt(0)]
    if hit.empty:
        return f"No sensor flags were recorded by {method} across {len(flags):,} rows."
    leader = hit.idxmax()
    count = int(hit.at[leader])
    return (
        f"{len(hit):,} sensors had flags from {method}. "
        f"{leader} had the most, with {count:,} flagged rows ({100 * count / len(flags):.1f}%)."
    )


def _trajectory(scores, flags, thresholds, title, metric) -> go.Figure:
    eligible = scores.notna().any()
    selected = flags.sum()[eligible].sort_values(ascending=False, kind="stable").head(5).index
    figure = go.Figure()
    for sensor, color in zip(selected, qualitative.Plotly):
        series = scores[sensor]
        hits = series[flags[sensor]]
        limit = thresholds[sensor]
        if np.isscalar(limit):
            limit = pd.Series(limit, index=series.index)
        figure.add_scatter(x=series.index.tolist(), y=series, name=str(sensor), legendgroup=str(sensor),
                           mode="lines", line_color=color)
        figure.add_scatter(x=hits.index.tolist(), y=hits, name=f"{sensor} flag", legendgroup=str(sensor),
                           mode="markers", marker={"color": color, "symbol": "x", "size": 8}, showlegend=False)
        for sign in (-1, 1):
            figure.add_scatter(x=limit.index.tolist(), y=sign * limit, name=f"{sensor} threshold",
                               legendgroup=str(sensor), line={"color": color, "dash": "dot", "width": 1},
                               mode="lines", showlegend=False)
    figure.update_layout(title=title, yaxis_title=metric, xaxis_title=_time_axis(scores.index), height=430)
    if len(selected) == 0:
        _empty_chart(figure, "No sensor had enough readings for a rolling baseline.")
    return figure


def _envelope_figure(readings: pd.DataFrame, flags: pd.DataFrame, envelope: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    available = envelope.dropna().index
    if len(available) == 0:
        figure.update_layout(title="IQR baseline envelope")
        _empty_chart(figure, "No IQR baseline could be estimated for a varying sensor.")
        return figure

    sensor = flags[available].sum().idxmax()
    limits = envelope.loc[sensor]
    values = readings[sensor]
    hits = values[flags[sensor]]
    figure.add_hrect(y0=limits.q1, y1=limits.q3, fillcolor="#d6eae5", line_width=0, layer="below")
    figure.add_hline(y=limits.lower, line_color="#458578", line_dash="dot")
    figure.add_hline(y=limits.upper, line_color="#458578", line_dash="dot")
    figure.add_scatter(x=values.index.tolist(), y=values, mode="lines", name=str(sensor), line_color="#27648a")
    figure.add_scatter(x=hits.index.tolist(), y=hits, mode="markers", name="Outside IQR fences",
                       marker={"color": "#ac4d24", "symbol": "x"})
    figure.update_layout(title=f"IQR baseline envelope for {sensor}", yaxis_title="Sensor reading",
                         xaxis_title=_time_axis(readings.index), height=430)
    return figure


def _ranking_figure(scores: pd.Series) -> go.Figure:
    scores = scores.dropna().sort_values(ascending=False, kind="stable")
    colors = [SENSOR_COLORS[i % len(SENSOR_COLORS)] for i in range(len(scores))]
    figure = go.Figure(go.Bar(x=scores.index.tolist(), y=scores, marker_color=colors))
    figure.update_layout(title="Sensor drift score", yaxis_title="Share of rows flagged (%)")
    figure.update_xaxes(type="category", tickangle=-55, nticks=20, automargin=True)
    figure.update_yaxes(range=[0, 105])
    if scores.empty:
        _empty_chart(figure, "No drift scores are available.")
    return figure


def _time_axis(index: pd.Index) -> str:
    return "Timestamp" if isinstance(index, pd.DatetimeIndex) else "Row index"


def _empty_chart(figure: go.Figure, message: str) -> None:
    figure.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", text=message, showarrow=False)
