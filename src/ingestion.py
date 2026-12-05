"""
src/ingestion.py
================
Phase 1 — Data Ingestion & Preprocessing

Provides a single public function:

    load_sensor_file(path) -> (df_sensors, df_labels, metadata)

Responsibilities
----------------
- Load CSV or Excel files from any path.
- Auto-detect and strip the label column:
    * ``Normal/Attack``, ``Attack`` (SWaT/WADI pattern)
    * ``Failure_Type``  (industrial dataset: No_Failure → Normal, else → Attack)
- Detect ``Date`` + ``Time`` columns and merge them into a single
  ``pd.DatetimeIndex`` (WADI pattern).
- Detect a ``Seq_Index`` column and use it as a named integer index.
- Drop known non-sensor string-only metadata columns (Batch_ID, Log_ID,
  Machine_ID, Line, Shift, and any column that remains entirely non-numeric
  after coercion).
- Return a clean float64 sensor DataFrame, an optional label Series,
  and a metadata dict for use by all downstream modules.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ── Constants ────────────────────────────────────────────────────────────────

# Column names that identify the label column (case-insensitive match)
_LABEL_COLUMN_NAMES: tuple[str, ...] = ("normal/attack", "attack", "failure_type")

# Column names that hold date/time components (WADI pattern)
_DATE_COL = "date"
_TIME_COL = "time"

# Column to use as the row index when present (industrial dataset pattern)
_SEQ_INDEX_COL = "seq_index"

# Known non-sensor string metadata columns to always drop
_METADATA_COLS: frozenset[str] = frozenset({
    "batch_id", "log_id", "machine_id", "line", "shift",
})


# ── Public API ───────────────────────────────────────────────────────────────

def class_names(metadata: dict) -> tuple[str, str]:
    if str(metadata.get("label_column")).casefold() == "failure_type":
        return "No failure", "Failure"
    return "Normal", "Attack"

def load_sensor_file(
    path: str | os.PathLike,
) -> tuple[pd.DataFrame, Optional[pd.Series], dict]:
    """Load a sensor dataset from a CSV or Excel file.

    Parameters
    ----------
    path:
        Absolute or relative path to a ``.csv`` or ``.xlsx`` / ``.xls`` file.

    Returns
    -------
    df_sensors : pd.DataFrame
        Float64 DataFrame containing only sensor columns.
        Index is either an integer RangeIndex (SWAT) or a DatetimeIndex (WADI).

    df_labels : pd.Series or None
        String Series of ground-truth labels (``"Normal"`` / ``"Attack"``),
        aligned with ``df_sensors``.  ``None`` when no label column is found.
        For ``Failure_Type`` columns, ``"No_Failure"`` is mapped to ``"Normal"``
        and any other failure category is mapped to ``"Attack"``.

    metadata : dict
        Keys:
          ``dataset_name``   – stem of the filename, e.g. ``"SWAT_Dataset"``
          ``sensor_columns`` – list of sensor column names
          ``label_column``   – original label column name or ``None``
          ``row_count``      – number of rows in ``df_sensors``
          ``has_timestamps`` – ``True`` when a DatetimeIndex was created
          ``file_path``      – resolved absolute path string

    Raises
    ------
    FileNotFoundError
        When *path* does not exist.
    ValueError
        When the file extension is not supported.
    """
    path = Path(path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    # ── 1. Load raw file ──────────────────────────────────────────────────
    ext = path.suffix.lower()
    if ext == ".csv":
        raw: pd.DataFrame = pd.read_csv(path, low_memory=False)
    elif ext in (".xlsx", ".xls"):
        raw = pd.read_excel(path)
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Expected .csv, .xlsx, or .xls."
        )

    # ── 2. Strip whitespace from column names ─────────────────────────────
    raw.columns = [c.strip() for c in raw.columns]

    # ── 3. Detect and extract label column ───────────────────────────────
    label_column: Optional[str] = None
    df_labels: Optional[pd.Series] = None

    for col in raw.columns:
        if col.strip().lower() in _LABEL_COLUMN_NAMES:
            label_column = col
            raw_labels = raw[col].astype("string").str.strip()
            # Normalise Failure_Type values → "Normal" / "Attack"
            if col.strip().lower() == "failure_type":
                known = raw_labels.notna() & ~raw_labels.str.casefold().isin(["", "unknown", "unlabeled", "?"])
                df_labels = raw_labels.str.casefold().eq("no_failure").map({True: "Normal", False: "Attack"}).where(known)
            else:
                df_labels = raw_labels
            break

    # ── 4. Detect Date + Time columns → DatetimeIndex ────────────────────
    has_timestamps = False
    cols_lower = {c.lower(): c for c in raw.columns}

    if _DATE_COL in cols_lower and _TIME_COL in cols_lower:
        date_col = cols_lower[_DATE_COL]
        time_col = cols_lower[_TIME_COL]
        try:
            combined = pd.to_datetime(
                raw[date_col].astype(str) + " " + raw[time_col].astype(str),
            )
            has_timestamps = True
        except Exception:
            combined = None

        # Drop the raw date/time columns from the working DataFrame
        raw = raw.drop(columns=[date_col, time_col])
    else:
        combined = None

    # ── 4b. Detect Seq_Index → use as named integer index ────────────────
    seq_index_series: Optional[pd.Series] = None
    if _SEQ_INDEX_COL in cols_lower:
        seq_col = cols_lower[_SEQ_INDEX_COL]
        try:
            seq_index_series = pd.to_numeric(raw[seq_col], errors="coerce").astype("Int64")
        except Exception:
            seq_index_series = None
        raw = raw.drop(columns=[seq_col])

    # ── 5. Build the sensor-only DataFrame ───────────────────────────────
    # Columns to always drop: label + known metadata string columns
    drop_cols: list[str] = []
    if label_column is not None:
        drop_cols.append(label_column)
    for col in raw.columns:
        if col.strip().lower() in _METADATA_COLS:
            drop_cols.append(col)

    df_work = raw.drop(columns=drop_cols, errors="ignore")

    # Coerce every remaining column to float64; non-convertible → NaN
    df_sensors = df_work.apply(pd.to_numeric, errors="coerce").astype(np.float64)

    # Drop columns that are entirely NaN after coercion (pure string columns)
    all_nan_cols = df_sensors.columns[df_sensors.isna().all() & df_work.notna().any()].tolist()
    if all_nan_cols:
        df_sensors = df_sensors.drop(columns=all_nan_cols)

    # Apply Seq_Index as the DataFrame index when available
    if seq_index_series is not None and not has_timestamps:
        df_sensors.index = seq_index_series.values
        df_sensors.index.name = "Seq_Index"
        if df_labels is not None:
            df_labels.index = seq_index_series.values
            df_labels.index.name = "Seq_Index"

    # Apply the DatetimeIndex when timestamps were parsed successfully
    elif has_timestamps and combined is not None:
        df_sensors.index = combined
        if df_labels is not None:
            df_labels.index = combined

    # ── 6. Build metadata dict ────────────────────────────────────────────
    sensor_columns: list[str] = list(df_sensors.columns)

    metadata: dict = {
        "dataset_name": path.stem,
        "sensor_columns": sensor_columns,
        "label_column": label_column,
        "row_count": len(df_sensors),
        "has_timestamps": has_timestamps,
        "file_path": str(path),
    }

    return df_sensors, df_labels, metadata
