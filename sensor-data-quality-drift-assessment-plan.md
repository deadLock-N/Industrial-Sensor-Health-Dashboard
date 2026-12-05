# Sensor Data Quality & Drift Assessment
## Project Plan — Data Analytics & Statistics

---

## Project Overview

**Title:** Sensor Data Quality & Drift Assessment
**Domain:** Industrial IoT / Cyber-Physical Systems — Data Analytics & Statistics
**Goal:** Build a fully automated Python pipeline that ingests raw sensor readings from CSV/Excel
files, performs rigorous statistical quality assessment and drift detection, and produces a
publication-quality static HTML dashboard where **every plot is accompanied by an auto-generated
summary caption** that narrates the key statistical insight in plain language.

**Datasets in workspace:**
| File | Sensors | Label Column | Timestamp |
|---|---|---|---|
| `SWAT_Dataset.csv` | 36 named + 16 generic = 52 total | `Normal/Attack` | None (row index) |
| `WADI.csv` | 23 named + 100 generic = 123 total | `Attack` | `Date` + `Time` @ 10 s cadence |

All sensor values are pre-normalised floats. Labels are ground-truth annotations carried for
evaluation purposes only — all detection logic is fully unsupervised.

**Non-goals:**
- Real-time streaming / database ingestion
- Machine-learning anomaly models
- Alert or notification systems

---

## Phase 1 — Project Setup & Data Ingestion

**Status:** `[x] done`

### Intent
Establish the project skeleton and a schema-aware ingestion layer that reads any CSV/Excel file,
normalises column names, extracts metadata, and emits a clean typed DataFrame with a separated label
Series — ready for all downstream statistical analysis.

### Expected Outcomes
- Full directory skeleton with `src/`, `output/`, `data/watch/`, `tests/`, `config/`.
- `requirements.txt` listing all dependencies.
- `src/ingestion.py` with `load_sensor_file(path)` returning `(df_sensors, df_labels, metadata)`.
- `config/thresholds.yaml` with global defaults and per-sensor override slots.
- Both `SWAT_Dataset.csv` and `WADI.csv` load without errors; sensor columns and label columns
  are correctly separated.
- `tests/test_ingestion.py` passes for both datasets.

### Todo List
1. Create directory skeleton: `src/`, `output/`, `data/watch/`, `tests/`, `config/`, `notebooks/`.
2. Write `requirements.txt`:
   ```
   pandas>=2.0
   numpy>=1.26
   scipy>=1.11
   plotly>=5.18
   jinja2>=3.1
   pyyaml>=6.0
   pytest>=8.0
   ```
3. Write `src/ingestion.py`:
   - `load_sensor_file(path: str) -> tuple[pd.DataFrame, pd.Series | None, dict]`
   - Auto-detect label column (`Normal/Attack`, `Attack`, or absent); strip from sensor matrix.
   - Detect and parse `Date` + `Time` columns → single `pd.DatetimeIndex` (WADI pattern).
   - Return `metadata` dict: `dataset_name`, `sensor_columns`, `label_column`, `row_count`,
     `has_timestamps`, `file_path`.
4. Write `config/thresholds.yaml`:
   ```yaml
   global:
     value_range: [-5.0, 5.0]
     missing_tolerance_pct: 5.0
     zscore_window: 50
     zscore_threshold: 3.0
     iqr_baseline_pct: 20.0
     iqr_multiplier: 1.5
     cusum_sensitivity: 5.0
   per_sensor: {}   # e.g. LIT301: {value_range: [-2.0, 2.0]}
   ```
5. Write `tests/test_ingestion.py` — smoke tests: correct column counts, label separation,
   correct dtype for sensors (float64), correct index type for WADI (DatetimeIndex).

### Relevant Context
- `SWAT_Dataset.csv` header row has 52 named sensors (e.g. `P206`, `DPIT301`, `LIT301`) plus
  16 generic `Sensor_N` columns and final column `Normal/Attack`.
- `WADI.csv` has columns: `Date`, `Time`, 20 named sensors, 95 generic `Sensor_N`, `Attack`.
- Sensor values range approximately `[-0.15, 0.80]` in the first rows; global range `[-5, 5]`
  is intentionally loose to catch genuine gross outliers only.

---

## Phase 2 — Exploratory Data Analysis (EDA)

**Status:** `[x] done`

### Intent
Before running any detection algorithms, characterise each dataset statistically. Compute
descriptive statistics, correlation structure, value distributions, and class imbalance between
normal and attack labels. EDA outputs feed directly into the thresholds config and inform which
sensors to highlight in later phases.

Every EDA plot must include an auto-generated **summary caption** computed from the data.

### Expected Outcomes
- `src/eda.py` with an `run_eda(df, labels, metadata) -> EDAResult` function.
- `EDAResult` dataclass containing:
  - `descriptive_stats`: DataFrame (mean, std, min, max, skew, kurtosis) per sensor.
  - `correlation_matrix`: DataFrame of Pearson correlations between sensors.
  - `class_distribution`: dict with `normal_count`, `attack_count`, `attack_pct`.
  - `captions`: dict mapping plot name → auto-generated insight string.
- EDA figures written to `output/eda/` as individual HTML snippets for embedding.
- `tests/test_eda.py` with assertion that all caption strings are non-empty.

### Todo List
1. Implement `src/eda.py` — `run_eda(df, labels, metadata) -> EDAResult`:
   a. **Descriptive statistics** — `df.describe()` extended with `.skew()` and `.kurtosis()`.
   b. **Class distribution** — count `Normal` vs `Attack` rows from labels Series; compute
      `attack_pct`.
   c. **Correlation matrix** — Pearson `df.corr()` on sensor columns (subsample to 5 000 rows
      if dataset is large to stay responsive).
   d. **Value distribution per sensor** — histogram binned to 50 bins, normalised to density.
2. Implement caption generation function `_make_caption(stat_name, data) -> str`:
   - Descriptive stats caption: identify the sensor with the highest std, most skewed sensor,
     sensor with most kurtosis; narrate them in one sentence each.
   - Correlation caption: find the strongest positive and strongest negative pair; report
     coefficient and interpret (e.g. "strongly co-moving" / "inversely related").
   - Class distribution caption: state attack percentage and characterise imbalance severity
     (< 5% = "highly imbalanced", 5–20% = "moderately imbalanced", > 20% = "balanced").
   - Distribution caption: report how many sensors have |skew| > 1 (non-Gaussian) and how many
     have kurtosis > 3 (heavy-tailed).
3. Add `src/models.py` with `EDAResult`, `ValidationResult`, `DriftResult` dataclasses.
4. Write `tests/test_eda.py`.

### Relevant Context
- Pearson correlation uses all SWaT rows. WADI and other datasets use a reproducible 5,000-row
  sample only when the dataset exceeds 5,000 rows. Both supplied files use all rows.
- Caption strings must be computed programmatically from the actual result values — no hard-coded
  text. Use f-strings templated on computed statistics.

### EDA Plots, Captions & Summary Outcomes

| Plot | Caption Logic | Summary Outcome |
|---|---|---|
| Descriptive stats bar chart (std per sensor) | "Sensor `{top_std_sensor}` shows the highest variability (σ = `{val:.3f}`), suggesting it captures the most dynamic process behaviour." | Reveals which sensors carry the most signal energy. High-std sensors are the most informative for drift detection; low-std sensors near zero are likely binary status flags (valve open/closed) and may need separate treatment. |
| Correlation heatmap | "The strongest positive correlation (`{r:.2f}`) is between `{s1}` and `{s2}`, indicating co-moving process variables. The strongest inverse relationship (`{r:.2f}`) is between `{s3}` and `{s4}`." | Exposes tightly coupled sensor pairs (e.g. flow-in / flow-out on the same pipe). Pairs with r > 0.9 may be redundant; pairs with r < −0.7 form natural cross-check pairs where drift in one should trigger review of the other. |
| Class distribution pie / bar | "The dataset is `{severity}` with `{attack_pct:.1f}%` of records labelled as attack events (`{attack_count:,}` of `{total:,}` rows)." | Quantifies class imbalance severity, which directly determines expected false-positive rate. A highly imbalanced dataset (< 5% attack) means even a 95%-accurate detector produces mostly false positives, motivating precision-focused tuning of thresholds. |
| Skewness bar chart | "`{n_skewed}` of `{total_sensors}` sensors exhibit skew > 1, indicating non-Gaussian value distributions that motivate the use of IQR-based (robust) outlier methods alongside Z-score tests." | Sensors with high skewness violate the normality assumption of Z-score tests. This outcome directly justifies using IQR alongside Z-score: for skewed sensors the IQR method will be more reliable, while Z-score remains valid for symmetric sensors. |

---

## Phase 3 — Data Quality Validation

**Status:** `[x] done`

### Intent
Apply rule-based, threshold-driven quality checks to every sensor: missing-value rate, range
violations (values outside configured min/max), and constant-value detection (a sensor stuck at
one value is a hardware fault). Produce a per-sensor quality score and annotate every violating
row for downstream reporting.

Every quality plot must include an auto-generated **summary caption**.

### Expected Outcomes
- `src/validator.py` with `validate(df, metadata, config) -> ValidationResult`.
- `ValidationResult` contains:
  - `missing_mask`: boolean DataFrame (True = missing).
  - `range_mask`: boolean DataFrame (True = out-of-range violation).
  - `constant_sensors`: list of sensor names stuck at a single value.
  - `quality_score`: Series (0–100) per sensor, where 100 = no violations.
  - `overall_quality_score`: float — dataset-level mean quality score.
  - `captions`: dict mapping plot name → auto-generated insight string.
- `tests/test_validator.py` passes with synthetic data containing known violations.

### Todo List
1. Implement `src/validator.py`:
   - Load `config/thresholds.yaml`; resolve per-sensor overrides falling back to global defaults.
   - **Missing-value check:** `df.isnull()` → per-sensor missing rate; flag sensors above tolerance.
   - **Range check:** flag `(df < range_min) | (df > range_max)` per sensor.
   - **Constant-value check:** flag sensors where `df[col].nunique() == 1`.
   - **Quality score:** `quality_score[sensor] = 100 * (1 - (missing + range_violations) / n_rows)`.
   - **Overall score:** `mean(quality_score)`.
2. Implement caption generation inside `validator.py`:
   - Missing caption: "X of Y sensors have at least one missing value; sensor `{worst}` has the
     highest missing rate of `{pct:.1f}%`."
   - Range violation caption: "`{n_violated}` sensors recorded out-of-range values. Sensor
     `{worst}` has the highest violation rate (`{pct:.1f}%`), which may indicate sensor drift or
     calibration error."
   - Quality score caption: "Mean dataset quality score is `{score:.1f}/100`. `{n_good}` sensors
     score above 95 (excellent), `{n_poor}` score below 80 (poor)."
3. Write `tests/test_validator.py` — inject NaN rows, inject out-of-range values, inject constant
   column; assert expected quality scores and flags.

### Quality Validation Plots, Captions & Summary Outcomes

| Plot | Caption Logic | Summary Outcome |
|---|---|---|
| Missing-value heatmap (sensors × rows, binary) | Auto-caption from missing-value caption template above. | Shows whether missing values are random (scattered across the heatmap) or structural (entire sensors or time windows blanked out). Structural gaps indicate network outages or sensor disconnections; random gaps suggest intermittent transmission errors. Either pattern reduces confidence in quality scores for affected sensors. |
| Range-violation rate bar chart (per sensor, sorted) | Auto-caption from range violation template above. | Identifies sensors most prone to out-of-range readings. A small cluster of persistently violating sensors suggests systematic calibration drift or incorrect scaling, while isolated spikes in otherwise clean sensors are more consistent with transient process disturbances or cyber-attacks injecting spoofed values. |
| Quality score gauge / bar chart (per sensor) | Auto-caption from quality score template above. | Provides a single ranked list of sensor reliability. Sensors scoring below 80 should be deprioritised in downstream drift analysis or have their thresholds reviewed. Sensors scoring 100 with zero violations confirm baseline stability and serve as reference anchors. |
| Constant-sensor indicator table | "Sensors `{list}` recorded a single constant value throughout the entire dataset, which is a strong indicator of sensor malfunction or data feed interruption." | Constant-value sensors are uninformative and can mask real faults. Their presence confirms a data-collection or hardware problem rather than a process anomaly, and they must be excluded from drift detection to prevent false negatives contaminating drift scores. |

---

## Phase 4 — Statistical Drift Detection

**Status:** `[x] done`

### Intent
Detect temporal drift and anomalous behaviour in each sensor using three complementary statistical
methods: (1) rolling Z-score for point anomalies, (2) IQR baseline comparison for distributional
shift, and (3) CUSUM mean-shift detection for persistent level changes. Combine the three scores
into a unified **Drift Score** (0–100) per sensor. Each detection method produces a boolean flag
DataFrame and a human-readable explanation of the detected events.

Every drift plot must include an auto-generated **summary caption**.

### Expected Outcomes
- `src/drift_detector.py` with `detect_drift(df, metadata, config) -> DriftResult`.
- `DriftResult` contains:
  - `zscore_flags`: boolean DataFrame — rolling Z-score exceedances.
  - `iqr_flags`: boolean DataFrame — IQR baseline violations.
  - `cusum_flags`: boolean DataFrame — CUSUM level-shift detections.
  - `drift_score`: Series (0–100, higher = more drift) per sensor.
  - `top_drifting_sensors`: list of top-10 sensor names by drift score.
  - `captions`: dict mapping plot name → auto-generated insight string.
- `tests/test_drift_detector.py` passes with synthetic drift-injected data.

### Todo List
1. Implement `src/drift_detector.py`:
   a. **Rolling Z-score:**
      - Window = `config.zscore_window` (default 50 rows).
      - `z = (x - rolling_mean) / rolling_std`; flag `|z| > config.zscore_threshold` (default 3.0).
   b. **IQR Baseline:**
      - Baseline = first `config.iqr_baseline_pct`% of rows (default 20%).
      - Compute Q1, Q3, IQR on baseline per sensor.
      - Flag values outside `[Q1 - multiplier*IQR, Q3 + multiplier*IQR]` (default multiplier 1.5).
   c. **CUSUM Mean-Shift:**
      - Compute rolling baseline mean (window=50).
      - `cusum = cumsum(x - baseline_mean)`.
      - Flag when `|cusum| > sensitivity * rolling_std` (default sensitivity 5.0).
   d. **Drift Score:**
      - `drift_score = 100 * union_flag_fraction` where union = any of the three methods flagged.
2. Implement caption generation inside `drift_detector.py`:
   - Z-score caption: "`{n_sensors}` sensors triggered rolling Z-score anomalies. Sensor
     `{worst}` had `{count}` point anomalies (`{pct:.1f}%` of its readings), suggesting
     intermittent spikes or noise bursts."
   - IQR caption: "`{n_sensors}` sensors drifted outside their established baseline IQR envelope.
     This indicates a distributional shift — the sensor behaviour in later readings differs from
     the initial baseline period."
   - CUSUM caption: "`{n_sensors}` sensors showed persistent mean-level shifts detected by CUSUM.
     Sensor `{worst}` accumulated the largest cumulative deviation, suggesting a sustained process
     change or gradual sensor calibration drift."
   - Combined drift score caption: "Mean drift score across all sensors is `{score:.1f}/100`.
     `{n_critical}` sensors score above 50 (high drift risk), requiring priority review."
3. Write `tests/test_drift_detector.py` — inject a synthetic step-change, a spike sequence, and
   a gradual ramp; assert each is caught by the appropriate method.

### Drift Detection Plots, Captions & Summary Outcomes

| Plot | Caption Logic | Summary Outcome |
|---|---|---|
| Rolling Z-score time-series (top-5 sensors) | Auto-caption from Z-score template above. Annotate flagged points as red markers on the line. | Visualises instantaneous anomalies as isolated red spikes above the ±3σ threshold bands. A healthy sensor produces a smooth line within the bands; a drifting or attacked sensor shows clustered red markers. Clusters concentrated around the ground-truth attack windows validate the method; isolated clusters outside attack windows indicate false positives worth investigating as undocumented faults. |
| IQR envelope chart (baseline band + actual values) | Auto-caption from IQR template. Shade the Q1–Q3 baseline band; colour out-of-band readings orange. | Compares the sensor's established normal operating envelope (shaded baseline band) against its actual trajectory. When the orange out-of-band region grows progressively wider over time, it confirms gradual calibration drift rather than a sudden event. A sudden step outside the band is consistent with a setpoint change or actuator fault. |
| CUSUM trajectory chart (top-5 sensors) | Auto-caption from CUSUM template. Horizontal reference lines at ±threshold. | The CUSUM curve remains near zero for a stable sensor and ramps monotonically when a persistent level shift occurs. The slope of the ramp encodes the magnitude of the shift: a steep slope indicates a large, abrupt mean change; a gradual slope indicates slow drift accumulating over many readings. Threshold crossings correspond to detected shift events. |
| Drift score ranking bar chart (all sensors) | Auto-caption from combined drift score template. Colour bars: green < 20, yellow 20–50, red > 50. | Ranks all sensors by their combined drift exposure. Red-coded sensors (score > 50) have more than half their readings flagged by at least one method and represent the highest maintenance priority. The distribution shape matters: a few isolated red bars suggest targeted faults; many red bars suggest a systemic process shift affecting the whole plant. |
| Drift score vs Quality score scatter | Count sensors with quality below 80 and drift above 50. | Quality increases from left to right. Drift increases from bottom to top. Sensors in the upper left meet both thresholds. |

---

## Phase 5 — Comparative Analysis & Ground-Truth Evaluation

**Status:** `[x] done`

### Intent
Cross-reference detection results with the ground-truth `Normal/Attack` labels to measure how well
the unsupervised statistical methods align with known attack events. Compute precision, recall, and
F1 at the sensor-row level. Also compare the two datasets (SWAT vs WADI) side-by-side on key
quality and drift metrics to surface structural differences.

Every comparison plot must include an auto-generated **summary caption**.

### Expected Outcomes
- `src/evaluator.py` with `evaluate(validation, drift, labels, metadata) -> EvaluationResult`.
- `EvaluationResult` contains:
  - `precision`, `recall`, `f1`: per-method and combined (union) metrics.
  - `confusion_matrix`: 2×2 array.
  - `detection_overlap_pct`: what % of labelled attack rows were flagged by any method.
  - `captions`: dict mapping plot name → auto-generated insight string.
- Cross-dataset comparison DataFrame summarising SWAT vs WADI metrics.

### Todo List
1. Implement `src/evaluator.py`:
   - Build a row-level `any_flag` boolean Series = union of all drift and quality flags.
   - Align with ground-truth label Series (1 = Attack, 0 = Normal).
   - Compute confusion matrix; derive precision, recall, F1 using `sklearn`-free formula
     (pure numpy to avoid extra dependency).
   - Compute per-method metrics separately (zscore-only, iqr-only, cusum-only, quality-only).
2. Implement caption generation:
   - Confusion matrix caption: "Of `{total_attack}` labelled attack events, `{tp}` were correctly
     flagged (`{recall:.1%}` recall). `{fp}` normal rows were false positives (`{precision:.1%}`
     precision). F1 = `{f1:.3f}`."
   - Method comparison caption: "The CUSUM method achieved the highest recall (`{r:.1%}`),
     capturing persistent level-shift attacks. The Z-score method had the fewest false positives
     (precision = `{p:.1%}`), performing best on spike-type anomalies."
3. Add cross-dataset comparison logic: run full pipeline on both SWAT and WADI; build summary
   comparison table (mean quality score, mean drift score, sensor count, attack %, F1).
4. Cross-dataset caption: "SWAT achieves a mean quality score of `{s1:.1f}` versus WADI's
   `{s2:.1f}`. WADI exhibits `{x:.1f}×` higher mean drift, likely reflecting its longer temporal
   span and greater sensor heterogeneity."

### Evaluation Plots, Captions & Summary Outcomes

| Plot | Caption Logic | Summary Outcome |
|---|---|---|
| Confusion matrix heatmap | Auto-caption from confusion matrix template above. | The cell values reveal the trade-off between sensitivity and specificity. A large TP cell with a small FN cell confirms high recall — the system catches most attacks. A large FP cell means many normal readings are incorrectly flagged, which in an operational setting would cause alert fatigue. The ideal outcome for an unsupervised statistical method on imbalanced data is high recall (> 70%) with acceptable precision (> 40%). |
| Precision / Recall / F1 grouped bar (per method) | Auto-caption from method comparison template above. | Side-by-side bars per method make it immediately clear which statistical technique is best suited to which attack type. CUSUM typically leads on recall for persistent attacks; Z-score typically leads on precision for spike attacks; IQR bridges both. The combined (union) bar should achieve the best F1 by leveraging all three methods' complementary strengths. |
| Attack-flagged vs not-flagged timeline | "Red bands mark labelled attack windows; orange shading marks detection flags. Overlap between bands indicates successful detection; red-only gaps are missed attacks." | The timeline is the most interpretable output for a domain expert. It shows not just whether attacks were detected, but *when* and with what delay. Early detection (orange starts before the red band) is more valuable than late detection. Persistent orange outside red bands highlights false-positive-heavy sensors that should have their thresholds tightened. |
| Cross-dataset comparison bar chart | Summarize each dataset's sensor count, mean quality, mean drift, and combined F1. | Compare the two datasets under the same thresholds. The scores reflect the supplied files and the detector settings. |

---

## Phase 6 — Reporting & Interactive Dashboard

**Status:** `[x] done`

### Intent
Assemble all outputs from Phases 1–5 into two publishable artefacts per dataset run:
1. **`output/quality_report_{dataset}.csv`** — machine-readable, one row per sensor.
2. **`output/dashboard_{dataset}.html`** — a fully self-contained interactive HTML dashboard
   where every chart section is prefixed by its auto-generated statistical summary caption
   rendered as a styled annotation block beneath the chart title.

A `src/pipeline.py` CLI orchestrates the full run end-to-end.

### Expected Outcomes
- `src/reporter.py` with `generate_report(eda, validation, drift, evaluation, metadata, out_dir)`.
- `src/pipeline.py` CLI: `python -m src.pipeline --input <file>` runs all 5 phases and writes
  both output artefacts.
- `output/dashboard_{dataset}.html` structure:
  - **Section 0 — Dataset Overview:** summary table (rows, sensors, attack %, quality score).
  - **Section 1 — EDA:** descriptive stats chart, correlation heatmap, class distribution, skewness.
  - **Section 2 — Data Quality:** missing heatmap, violation bar, quality score bar.
  - **Section 3 — Drift Detection:** Z-score time-series, IQR envelope, CUSUM, drift score ranking.
  - **Section 4 — Evaluation:** confusion matrix, precision/recall bars, attack timeline.
  - Each chart is immediately followed by its `<div class="caption">` block containing the
    auto-generated insight text in italicised grey.
- `README.md` with setup instructions, usage examples, and annotated output screenshots.

### Todo List
1. Implement `src/reporter.py`:
   a. Build `quality_report` DataFrame — columns: `sensor`, `quality_score`, `drift_score`,
      `missing_rate_pct`, `range_violation_count`, `zscore_flag_count`, `iqr_flag_count`,
      `cusum_flag_count`, `detection_overlap` (Y/N if attack rows flagged).
   b. Build all Plotly figures from Phases 2–5 with `fig.update_layout(title_text=...)`.
   c. For each figure, generate its caption string by calling the relevant caption function from
      the respective module (EDA/validator/drift_detector/evaluator).
   d. Build HTML using Jinja2 template (`templates/dashboard.html.j2`):
      - Each section block: `<h2>Section Title</h2>` → Plotly div → `<p class="caption">...</p>`.
      - Plotly JS embedded inline (`include_plotlyjs="inline"` on first figure, `False` on rest).
   e. Write `output/dashboard_{dataset}.html` and `output/quality_report_{dataset}.csv`.
2. Write `templates/dashboard.html.j2` — Bootstrap-free, minimal CSS, responsive layout.
3. Implement `src/pipeline.py`:
   - `argparse` CLI: `--input`, `--output-dir` (default `output/`), `--config`.
   - Orchestrate: `load_sensor_file` → `run_eda` → `validate` → `detect_drift` → `evaluate` →
     `generate_report`.
   - Print phase-by-phase progress bar and final summary table to stdout.
4. Write `README.md`.
5. Run full pipeline on `SWAT_Dataset.csv` and `WADI.csv`; verify both output files render
   correctly in a browser with all captions visible.

### Caption Rendering Specification
Each caption block in the HTML must be rendered as:
```html
<div class="plot-caption">
  <span class="caption-label">📊 Insight: </span>
  <em>{auto_generated_caption_text}</em>
</div>
```
Styled with: `font-size: 0.9em; color: #555; border-left: 3px solid #4a90d9; padding-left: 8px; margin-top: 4px`.

### Relevant Context
- Plotly `include_plotlyjs="inline"` on the first figure; set `include_plotlyjs=False` on all
  subsequent figures in the same HTML to avoid ~3 MB duplication.
- For WADI, x-axis = `DatetimeIndex`; for SWAT, x-axis = integer row index.
- `output/` and `templates/` directories must be created by the reporter if absent.

---

## Target File Structure

```
d:\IBM PROJ 1212\
├── SWAT_Dataset.csv
├── WADI.csv
├── config/
│   └── thresholds.yaml
├── data/
│   └── watch/
├── output/
│   ├── eda/
│   ├── quality_report_SWAT_Dataset.csv
│   ├── quality_report_WADI.csv
│   ├── dashboard_SWAT_Dataset.html
│   └── dashboard_WADI.html
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── models.py
│   ├── eda.py
│   ├── validator.py
│   ├── drift_detector.py
│   ├── evaluator.py
│   ├── reporter.py
│   └── pipeline.py
├── templates/
│   └── dashboard.html.j2
├── tests/
│   ├── test_ingestion.py
│   ├── test_eda.py
│   ├── test_validator.py
│   ├── test_drift_detector.py
│   └── test_evaluator.py
├── requirements.txt
└── README.md
```

---

## Plot & Caption Registry (Full Reference)

| # | Phase | Plot Name | X-axis | Y-axis / Metric | Caption Source | Summary Outcome (what the plot reveals) |
|---|---|---|---|---|---|---|
| 1 | EDA | Std deviation bar | Sensor name | σ (std) | `eda.captions["descriptive_stats"]` | Which sensors vary most in the supplied readings. |
| 2 | EDA | Correlation heatmap | Sensor | Sensor | `eda.captions["correlation"]` | Coupled sensor pairs for cross-validation; redundant sensors that add no independent information. |
| 3 | EDA | Class distribution | Label class | Count | `eda.captions["class_distribution"]` | Share of recognized labels in each class. |
| 4 | EDA | Skewness and histograms | Sensor or reading | Skewness or density | `eda.captions["distribution"]` | Which readings are asymmetric and how each sensor's values are distributed. |
| 5 | Quality | Missing value heatmap | Row index | Sensor | `validation.captions["missing"]` | Whether gaps are random (transmission errors) or structural (sensor/network outages). |
| 6 | Quality | Range violation bar | Sensor | Violation % | `validation.captions["range"]` | Sensors with systematic calibration drift vs those with transient spikes or spoofed values. |
| 7 | Quality | Quality score bar | Sensor | Score (0–100) | `validation.captions["quality_score"]` | Ranked sensor reliability; < 80 sensors should be deprioritised or have thresholds reviewed. |
| 8 | Quality | Constant-sensor table | — | Unique value count | `validation.captions["constant"]` | Confirms hardware/logging faults; these sensors must be excluded from drift analysis. |
| 9 | Drift | Z-score time-series | Time / Row | Z-score | `drift.captions["zscore"]` | Instantaneous anomaly spikes; clusters near attack windows validate the method. |
| 10 | Drift | IQR envelope | Time / Row | Sensor value | `drift.captions["iqr"]` | Gradual vs sudden drift: progressive widening = calibration drift; step = setpoint/actuator fault. |
| 11 | Drift | CUSUM trajectory | Time / Row | Cumulative sum | `drift.captions["cusum"]` | Slope encodes shift magnitude; threshold crossings mark persistent level-change events. |
| 12 | Drift | Drift score ranking | Sensor | Drift score | `drift.captions["drift_score"]` | A few red bars = targeted faults; many red bars = systemic plant-wide process shift. |
| 13 | Drift | Drift vs Quality scatter | Quality score | Drift score | `reporter._drift_quality_chart` | Which sensors combine low quality with high drift. |
| 14 | Evaluation | Confusion matrix | Predicted | Actual | `evaluation.captions["confusion"]` | Sensitivity vs specificity trade-off; ideal target: recall > 70%, precision > 40%. |
| 15 | Evaluation | Method comparison bar | Method | Precision / Recall / F1 | `evaluation.captions["methods"]` | CUSUM best for persistent attacks; Z-score best for spikes; combined union achieves best F1. |
| 16 | Evaluation | Attack timeline | Time / Row | Flag (0/1) | `evaluation.captions["timeline"]` | Detection latency and false-positive density; most interpretable output for domain experts. |
| 17 | Evaluation | Cross-dataset comparison | Dataset | Metric | `reporter._comparison_chart` | Differences in the recorded quality, drift, attack share, and combined F1. |

---

## Implementation Notes

- **Caption contract:** every module that generates a figure must also populate its `captions` dict
  entry before returning its result dataclass. Caption text is a pure Python string; no HTML tags
  inside the string — the reporter wraps it in the HTML template.
- **Stateless pipeline:** each run re-processes from scratch; no incremental state is stored.
- **Vectorised computation:** all statistical operations use pandas/numpy broadcasting — no
  per-sensor Python loops.
- **Phase independence:** each phase's module is independently importable and testable without
  running the full pipeline.
- **Label isolation:** `Normal/Attack` and `Attack` columns are separated at ingestion and never
  passed into validation or drift functions — only into `evaluator.py`.
