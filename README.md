# Industrial Sensor Health Dashboard

> **Domain:** Industrial IoT / Cyber-Physical Systems — Data Analytics & Statistics  
> **Pipeline:** Fully automated Python pipeline for sensor quality scoring, statistical drift detection, and interactive HTML dashboard generation with auto-generated plot insight captions.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Datasets](#2-datasets)
3. [Project Structure](#3-project-structure)
4. [Installation](#4-installation)
5. [Usage](#5-usage)
6. [Pipeline Phases](#6-pipeline-phases)
7. [Output Artefacts](#7-output-artefacts)
8. [Configuration](#8-configuration)
9. [Running Tests](#9-running-tests)
10. [Plot & Dashboard Reference](#10-plot--dashboard-reference)

---

## 1. Project Overview

This project builds an end-to-end data analytics pipeline that:

- **Ingests** raw sensor readings from CSV/Excel files dropped into a watch folder
- **Analyses** data statistically through Exploratory Data Analysis (EDA)
- **Validates** data quality: missing values, range violations, constant-sensor detection
- **Detects drift** using three complementary statistical methods: Rolling Z-score, IQR Baseline Envelope, and CUSUM Mean-Shift
- **Evaluates** detection results against ground-truth attack labels (Precision, Recall, F1)
- **Reports** findings as a machine-readable CSV quality report and a fully self-contained interactive HTML dashboard

Every chart in the dashboard is accompanied by an **auto-generated summary caption** that narrates the key statistical insight in plain English — computed directly from the data, not hard-coded.

---

## 2. Datasets

| File | Rows | Sensors | Label column | Timestamp |
|---|---:|---:|---|---|
| `industrial_drift_combined_1000.csv` | 1,000 | 3 configured physical sensors | `Failure_Type` | `Seq_Index` |
| `SWAT_Dataset.csv` | 1,000 | 52 | `Normal/Attack` | Integer row index |
| `WADI.csv` | 500 | 123 | `Attack` | `Date` and `Time` columns at 10-second cadence |

- The industrial dataset supplies temperature, pressure, and speed in physical units. The supplied SWaT and WADI files contain normalized readings.
- Ground-truth labels are used to summarize class balance and evaluate flags. Quality validation and drift detection use only sensor readings.

---

## 3. Project Structure

```
.
├── SWAT_Dataset.csv              # Source dataset 1
├── WADI.csv                      # Source dataset 2
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── config/
│   └── thresholds.yaml           # Global + per-sensor detection thresholds
├── data/
│   └── watch/                    # Drop new CSV/Excel files here for processing
├── output/
│   ├── eda/                      # Individual EDA HTML snippets
│   ├── quality_report_SWAT_Dataset.csv
│   ├── quality_report_WADI.csv
│   ├── dataset_comparison.csv
│   ├── dashboard_SWAT_Dataset.html
│   └── dashboard_WADI.html
├── src/
│   ├── __init__.py
│   ├── ingestion.py              # Phase 1 — file loading & metadata extraction
│   ├── models.py                 # Shared dataclasses: EDAResult, ValidationResult, DriftResult, EvaluationResult
│   ├── thresholds.py             # Global settings and per-sensor overrides
│   ├── eda.py                    # Phase 2 — exploratory data analysis
│   ├── validator.py              # Phase 3 — rule-based quality validation
│   ├── drift_detector.py         # Phase 4 — Z-score, IQR, CUSUM drift detection
│   ├── evaluator.py              # Phase 5 — precision/recall evaluation vs ground truth
│   ├── reporter.py               # Phase 6 — CSV report + HTML dashboard generation
│   └── pipeline.py               # CLI entry-point — orchestrates all phases
├── templates/
│   └── dashboard.html.j2         # Jinja2 HTML dashboard template
└── tests/
    ├── test_ingestion.py
    ├── test_eda.py
    ├── test_validator.py
    ├── test_drift_detector.py
    ├── test_evaluator.py
    └── test_pipeline.py
```

---

## 4. Installation

### Prerequisites

- Python **3.10** or higher
- `pip` package manager

### Steps

```bash
# 1. Clone or download the project
git clone https://github.com/deadLock-N/Industrial-Sensor-Health-Dashboard.git
cd Industrial-Sensor-Health-Dashboard

# 2. (Recommended) Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 5. Usage

### Open the included industrial dashboard

Download the repository and open the [industrial dashboard HTML](output/Industrial%20Sensor%20Health%20Dashboard.html) in a browser. It runs offline.

### Run Phase 2 EDA on a single dataset

```bash
python -m src.eda --input SWAT_Dataset.csv
python -m src.eda --input WADI.csv --output-dir output/eda
python -m pytest tests/test_eda.py -q
```

Each run writes four HTML snippets with data-generated captions. Open a snippet in a browser with the shared `plotly.min.js` in the same directory to use it offline. The skewness chart includes a sensor selector for 50-bin probability-density histograms.

Use `run_eda(sensors, labels, metadata)` with the three values returned by `load_sensor_file`. The result exposes statistics, the Pearson matrix, class counts, captions, and Plotly figures. `write_eda_html(result, metadata["dataset_name"])` exports the same figures from Python.

Attack share uses recognized Normal and Attack labels as its denominator. It is undefined when no labels are recognized. Pearson correlation uses all SWaT rows and samples 5,000 rows for other datasets above that size. The remaining statistics and histograms use all available finite sensor readings. Kurtosis is reported as excess kurtosis.

### Run the full pipeline on a single dataset

```bash
python -m src.pipeline --input industrial_drift_combined_1000.csv
python -m src.pipeline --input SWAT_Dataset.csv
python -m src.pipeline --input WADI.csv
```

### Investigate flags and compare thresholds

Open **Sensor Investigation** in a generated dashboard to inspect a flagged sensor reading, nearby values, the IQR limits, and the rules that fired. Select a sensor and reading, click a sensor in **Drift and Quality by Sensor**, or click a cell in the timeline’s **Individual rows** view.

```bash
python -m src.pipeline --input industrial_drift_combined_1000.csv --tune-thresholds
```

**Threshold Tuning** searches 120 combinations of existing Z-score, IQR, and CUSUM settings on the first 60% of ordered readings. It selects by F1, breaking ties by fewer false alarms. The last 40% scores the configured and selected thresholds with the same earlier IQR reference and prior-reading windows. The comparison uses the three drift rules. It reports the selected values without updating the YAML configuration.

### Compare the supplied datasets

```bash
python -m src.pipeline --input SWAT_Dataset.csv --input WADI.csv
```

This batch writes both dashboards, both quality reports, and `output/dataset_comparison.csv`. Each dashboard includes the comparison chart.

### Process a folder or choose custom settings

```bash
python -m src.pipeline --watch-dir data/watch
python -m src.pipeline --input WADI.csv --config config/thresholds.yaml --output-dir results/
```

The folder command processes the CSV, XLSX, and XLS files present at the time it runs. Pass `--help` to see the CLI options.

### Results with the default thresholds

| Dataset | Positive-label share | Mean quality | Mean drift | Combined precision | Combined recall | Combined F1 |
|---|---:|---:|---:|---:|---:|---:|
| Industrial | 50.7% | 100.0 | 79.2 | 53.0% | 98.0% | 0.688 |
| SWaT | 15.0% | 93.2 | 87.9 | 15.1% | 95.3% | 0.260 |
| WADI | 10.0% | 86.0 | 81.6 | 10.0% | 90.0% | 0.181 |

The industrial report evaluates recorded equipment failures. SWaT and WADI use attack labels. These figures use the checked-in configuration, including its global range of −1 to 1,000 for sensors without individual overrides.

---

## 6. Pipeline Phases

| Phase | Module | Description |
|---|---|---|
| 1 — Ingestion | `src/ingestion.py` | Load CSV/Excel, detect and strip label column, parse timestamps (WADI), return typed DataFrame + metadata. |
| 2 — EDA | `src/eda.py` | Descriptive statistics, Pearson correlation matrix, class distribution, skewness analysis. |
| 3 — Quality Validation | `src/validator.py` | Missing-value check, range violation check, constant-sensor detection, per-sensor quality score (0–100). |
| 4 — Drift Detection | `src/drift_detector.py` | Rolling Z-score (window=50, threshold=3σ), IQR baseline envelope, CUSUM mean-shift detection, combined drift score (0–100). |
| 5 — Evaluation | `src/evaluator.py` | Align detection flags with ground-truth labels; compute Precision, Recall, F1 per method and combined. Cross-dataset SWAT vs WADI comparison. |
| 6 — Reporting | `src/reporter.py` | Write the per-sensor CSV and an offline dashboard with plots selected for the available data. |

---

## 7. Output Artefacts

### `output/quality_report_{dataset}.csv`

One row per sensor. Columns:

| Column | Description |
|---|---|
| `sensor` | Sensor name |
| `quality_score` | 0–100; 100 = no violations |
| `drift_score` | 0–100; higher = more drift detected |
| `missing_rate_pct` | Percentage of missing readings |
| `range_violation_count` | Number of out-of-range readings |
| `zscore_flag_count` | Readings flagged by rolling Z-score |
| `iqr_flag_count` | Readings flagged outside IQR baseline envelope |
| `cusum_flag_count` | Readings flagged by CUSUM mean-shift |
| `detection_overlap` | `Y` if a sensor's quality or drift flag overlaps a labeled attack row, `N` otherwise, blank when ground truth is unavailable |

### `output/dashboard_{dataset}.html`

A fully self-contained interactive HTML file (Plotly JS bundled inline — no internet connection required). Dashboard sections:

| Section | Charts |
|---|---|
| 0 — Dataset Overview | Summary statistics table |
| 1 — EDA | Std deviation bar, Correlation heatmap, Class distribution, Skewness and selectable sensor histograms |
| 2 — Data Quality | Check totals, with detail for observed missing readings, range violations, differing quality scores, and constant sensors |
| 3 — Drift Detection | Z-score time-series, IQR envelope, CUSUM trajectory, drift ranking, paired quality and drift scores |
| 4 — Evaluation | Confusion matrix, scored methods, outcomes by consecutive rows with individual-row detail, and comparison for multi-file runs |

The method chart shows quality rules when they flag evaluated rows. It groups the combined result with a method only when their labeled-row decisions match exactly. Hover over a metric for detected, missed, and false-alarm counts. The timeline also includes unlabeled rows where ground truth is missing.

Each chart is followed by a caption generated from the values it displays. The default configuration uses the prior 50 rows for rolling statistics and the first 20% of rows for the IQR baseline. IQR flags apply after that baseline. The drift score is the share of rows flagged by at least one drift method. Combined evaluation also includes row-level missing and range flags. Metrics are calculated only on rows with recognized labels.

![SWaT dashboard overview and sensor-variability chart with its generated caption](output/dashboard_preview.png)

---

## 8. Configuration

Edit `config/thresholds.yaml` to tune detection sensitivity:

```yaml
global:
  value_range: [-5.0, 5.0]        # Acceptable min/max sensor value
  missing_tolerance_pct: 5.0      # Max % missing values before flagging a sensor
  zscore_window: 50               # Rolling window size for Z-score (rows)
  zscore_threshold: 3.0           # |Z| threshold to flag a point anomaly
  iqr_baseline_pct: 20.0          # First N% of rows used as the normal baseline
  iqr_multiplier: 1.5             # IQR fence multiplier (standard = 1.5)
  cusum_sensitivity: 5.0          # CUSUM threshold as a multiple of rolling std

per_sensor:
  # Override thresholds for individual sensors, e.g.:
  # LIT301:
  #   value_range: [-2.0, 2.0]
  # AIT401:
  #   zscore_threshold: 2.5
```

---

## 9. Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run a specific phase's tests
pytest tests/test_validator.py -v
pytest tests/test_drift_detector.py -v
```

Ingestion tests include the supplied CSVs. The remaining tests use synthetic readings and labels to check thresholds, flags, scores, report contents, and the end-to-end pipeline.

---

## 10. Plot & Dashboard Reference

| # | Phase | Plot | What It Reveals |
|---|---|---|---|
| 1 | EDA | Std deviation bar | Most dynamic sensors vs binary status flags |
| 2 | EDA | Correlation heatmap | Coupled / redundant sensor pairs |
| 3 | EDA | Class distribution | Attack imbalance severity |
| 4 | EDA | Skewness bar | Non-Gaussian sensors — justifies IQR usage |
| 5 | Quality | Missing-value heatmap | Random vs structural data gaps |
| 6 | Quality | Range violation bar | Calibration drift vs transient spikes |
| 7 | Quality | Quality score bar | Ranked sensor reliability |
| 8 | Quality | Constant-sensor table | Hardware / logging faults |
| 9 | Drift | Z-score time-series | Instantaneous point anomalies |
| 10 | Drift | IQR envelope | Gradual drift vs sudden step changes |
| 11 | Drift | CUSUM trajectory | Persistent mean-level shifts |
| 12 | Drift | Drift score ranking | Targeted vs systemic plant-wide faults |
| 13 | Drift | Quality and drift by sensor | Compare the two scores for each sensor in drift rank order |
| 14 | Evaluation | Confusion matrix | Sensitivity vs specificity trade-off |
| 15 | Evaluation | Detection performance by method | Precision, recall, and F1 across labeled rows |
| 16 | Evaluation | Detection outcomes timeline | Detected events, false alarms, misses, clear rows, and unlabeled readings |
| 17 | Evaluation | Cross-dataset comparison | SWAT vs WADI structural differences |
