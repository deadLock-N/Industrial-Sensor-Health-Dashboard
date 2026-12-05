"""
tests/test_ingestion.py
=======================
Smoke tests for src/ingestion.py — Phase 1.

Test strategy
-------------
- One integration test class runs against the real industrial dataset
  (industrial_drift_combined_1000.csv).
- Unit tests use small synthetic DataFrames written to temp files,
  covering edge-cases: absent label column, non-convertible columns,
  Failure_Type mapping, Seq_Index promotion, metadata column dropping,
  and Excel format errors.

All tests are independent and require no network access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Resolve project root so tests work regardless of where pytest is invoked
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDUSTRIAL_PATH = PROJECT_ROOT / "industrial_drift_combined_1000.csv"

from src.ingestion import load_sensor_file


# ── Integration tests: real dataset ──────────────────────────────────────────

@pytest.mark.skipif(
    not INDUSTRIAL_PATH.exists(),
    reason="industrial_drift_combined_1000.csv not present",
)
class TestIndustrialDataset:
    """Tests against industrial_drift_combined_1000.csv."""

    def setup_method(self):
        self.df, self.labels, self.meta = load_sensor_file(INDUSTRIAL_PATH)

    def test_returns_three_values(self):
        assert self.df is not None
        assert self.labels is not None
        assert self.meta is not None

    def test_sensor_dataframe_dtype(self):
        """Every sensor column must be float64."""
        assert (self.df.dtypes == np.float64).all(), (
            f"Non-float64 columns: {list(self.df.dtypes[self.df.dtypes != np.float64].index)}"
        )

    def test_label_column_separated(self):
        """Failure_Type must NOT appear in the sensor DataFrame."""
        assert "Failure_Type" not in self.df.columns

    def test_metadata_cols_dropped(self):
        """Non-sensor string columns must be fully removed."""
        for col in ("Batch_ID", "Log_ID", "Machine_ID", "Line", "Shift"):
            assert col not in self.df.columns, f"Metadata column '{col}' still present"

    def test_seq_index_dropped_from_sensors(self):
        """Seq_Index must become the DataFrame index, not a sensor column."""
        assert "Seq_Index" not in self.df.columns

    def test_seq_index_is_index(self):
        """Seq_Index values must be the DataFrame's index."""
        assert self.df.index.name == "Seq_Index"
        assert self.df.index[0] == 1   # first row Seq_Index = 1

    def test_expected_sensor_columns(self):
        """Exactly the 7 numeric measurement columns must remain."""
        expected = {
            "Temp_C", "Pressure_PSI", "Speed_RPM",
            "Total_Units", "Defective_Units", "Downtime_Mins", "Repair_Cost_INR",
        }
        actual = set(self.df.columns)
        assert actual == expected, (
            f"Sensor columns mismatch.\n  Expected: {sorted(expected)}\n  Got: {sorted(actual)}"
        )

    def test_row_count(self):
        assert len(self.df) == 1000
        assert self.meta["row_count"] == 1000

    def test_label_mapping(self):
        """Failure_Type values must be mapped to 'Normal' or 'Attack' only."""
        unique = set(self.labels.unique())
        assert unique <= {"Normal", "Attack"}, f"Unexpected label values: {unique}"

    def test_attack_label_present(self):
        """Dataset must contain at least some 'Attack' rows (Mechanical/Calibration/Electrical)."""
        assert "Attack" in self.labels.values

    def test_label_length_matches_df(self):
        assert len(self.labels) == len(self.df)

    def test_no_timestamp_index(self):
        """Industrial dataset has no Date/Time columns."""
        assert not self.meta["has_timestamps"]

    def test_metadata_keys(self):
        for key in ("dataset_name", "sensor_columns", "label_column",
                    "row_count", "has_timestamps", "file_path"):
            assert key in self.meta, f"Missing metadata key: {key}"

    def test_metadata_dataset_name(self):
        assert self.meta["dataset_name"] == "industrial_drift_combined_1000"

    def test_metadata_sensor_columns_match_df(self):
        assert set(self.meta["sensor_columns"]) == set(self.df.columns)


# ── Unit tests: synthetic data ────────────────────────────────────────────────

class TestFailureTypeLabelMapping:
    """Failure_Type values must map correctly to Normal / Attack."""

    def test_blank_or_unknown_failure_type_is_unlabeled(self, tmp_path):
        file = tmp_path / "labels.csv"
        file.write_text("Temp_C,EmptySensor,Failure_Type\n1,,\n2,,Unknown\n3,,Mechanical\n", encoding="utf-8")
        frame, labels, _ = load_sensor_file(file)
        assert frame["EmptySensor"].isna().all()
        assert labels.isna().tolist() == [True, True, False]
        assert labels.iloc[2] == "Attack"

    def test_no_failure_maps_to_normal(self, tmp_path):
        csv = (
            "Seq_Index,Temp_C,Failure_Type\n"
            "1,185.0,No_Failure\n"
            "2,190.0,Mechanical\n"
            "3,195.0,Calibration\n"
            "4,188.0,Electrical\n"
            "5,183.0,No_Failure\n"
        )
        p = tmp_path / "failure.csv"
        p.write_text(csv)
        _, labels, _ = load_sensor_file(p)

        assert list(labels) == ["Normal", "Attack", "Attack", "Attack", "Normal"]

    def test_failure_type_not_in_sensors(self, tmp_path):
        csv = "Seq_Index,Temp_C,Failure_Type\n1,185.0,No_Failure\n"
        p = tmp_path / "ft.csv"
        p.write_text(csv)
        df, _, _ = load_sensor_file(p)
        assert "Failure_Type" not in df.columns


class TestMetadataColumnDropping:
    """Known metadata string columns must be removed from the sensor DataFrame."""

    def test_batch_id_line_shift_dropped(self, tmp_path):
        csv = (
            "Batch_ID,Seq_Index,Line,Shift,Temp_C,Failure_Type\n"
            "BATCH_1,1,Line_A,Morning,185.0,No_Failure\n"
            "BATCH_2,2,Line_B,Night,190.0,Mechanical\n"
        )
        p = tmp_path / "meta.csv"
        p.write_text(csv)
        df, labels, meta = load_sensor_file(p)

        assert "Batch_ID" not in df.columns
        assert "Line" not in df.columns
        assert "Shift" not in df.columns
        assert "Temp_C" in df.columns
        assert list(labels) == ["Normal", "Attack"]


class TestSeqIndexPromotion:
    """Seq_Index must become the named index, not a sensor column."""

    def test_seq_index_becomes_index(self, tmp_path):
        csv = "Seq_Index,Temp_C,Pressure_PSI\n10,185.0,50.0\n11,186.0,51.0\n"
        p = tmp_path / "seq.csv"
        p.write_text(csv)
        df, _, meta = load_sensor_file(p)

        assert "Seq_Index" not in df.columns
        assert df.index.name == "Seq_Index"
        assert list(df.index) == [10, 11]


class TestNoLabelColumn:
    """When no label column is present, df_labels must be None."""

    def test_returns_none_labels(self, tmp_path):
        csv = "SensorA,SensorB\n1.0,2.0\n3.0,4.0\n"
        p = tmp_path / "no_label.csv"
        p.write_text(csv)
        df, labels, meta = load_sensor_file(p)

        assert labels is None
        assert meta["label_column"] is None
        assert list(df.columns) == ["SensorA", "SensorB"]


class TestNonNumericColumnsCoerced:
    """Non-numeric sensor values must be coerced to NaN, not raise an error."""

    def test_coercion_to_nan(self, tmp_path):
        csv = "SensorA,SensorB,Failure_Type\n1.0,bad_val,No_Failure\n2.0,3.0,Mechanical\n"
        p = tmp_path / "bad.csv"
        p.write_text(csv)
        df, labels, _ = load_sensor_file(p)

        assert df["SensorB"].isna().iloc[0]
        assert df["SensorB"].iloc[1] == pytest.approx(3.0)
        assert list(labels) == ["Normal", "Attack"]


class TestAllNaNColumnDropped:
    """A column that is entirely non-numeric must be dropped after coercion."""

    def test_pure_string_col_dropped(self, tmp_path):
        csv = "Temp_C,Notes\n185.0,ok\n190.0,warn\n"
        p = tmp_path / "str_col.csv"
        p.write_text(csv)
        df, _, _ = load_sensor_file(p)

        assert "Notes" not in df.columns
        assert "Temp_C" in df.columns


class TestFileNotFound:
    def test_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_sensor_file("does_not_exist.csv")


class TestUnsupportedExtension:
    def test_raises_value_error(self, tmp_path):
        p = tmp_path / "data.json"
        p.write_text("{}")
        with pytest.raises(ValueError, match="Unsupported file extension"):
            load_sensor_file(p)


class TestWhitespaceInColumnNames:
    """Column names with leading/trailing whitespace must be stripped."""

    def test_whitespace_stripped(self, tmp_path):
        csv = " SensorA , SensorB ,Failure_Type\n1.0,2.0,No_Failure\n"
        p = tmp_path / "ws.csv"
        p.write_text(csv)
        df, labels, _ = load_sensor_file(p)

        assert "SensorA" in df.columns
        assert "SensorB" in df.columns
        assert "Failure_Type" not in df.columns


class TestSyntheticTimestampParsing:
    """Date + Time columns must be merged into a DatetimeIndex."""

    def test_datetime_index_created(self, tmp_path):
        csv = (
            "Date,Time,SensorA,Attack\n"
            "2024-01-01,00:00:00,1.0,Normal\n"
            "2024-01-01,00:00:10,2.0,Normal\n"
        )
        p = tmp_path / "ts.csv"
        p.write_text(csv)
        df, labels, meta = load_sensor_file(p)

        assert meta["has_timestamps"] is True
        assert isinstance(df.index, pd.DatetimeIndex)
        assert "Date" not in df.columns
        assert "Time" not in df.columns
        assert len(df) == 2
