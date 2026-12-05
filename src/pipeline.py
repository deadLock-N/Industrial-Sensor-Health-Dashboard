"""Command-line entry point for the sensor assessment pipeline."""

import argparse
from pathlib import Path

import pandas as pd

from ._files import dataset_slug, write_text
from .drift_detector import detect_drift
from .eda import run_eda, write_eda_html
from .evaluator import comparison_row, evaluate
from .ingestion import load_sensor_file
from .reporter import generate_report
from .thresholds import load_config, physical_sensors as get_physical_sensors
from .tuning import tune_thresholds
from .validator import validate


_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml"
_INPUT_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def run_pipeline(
    inputs: list[Path], output_dir: str | Path = "output", config_file: Path = _DEFAULT_CONFIG,
    *, tune: bool = False,
) -> pd.DataFrame:
    if not inputs:
        raise ValueError("Provide at least one sensor file.")
    output_dir = Path(output_dir)
    input_paths = [Path(path) for path in inputs]
    output_names = [dataset_slug(path.stem).casefold() for path in input_paths]
    if len(set(output_names)) != len(output_names):
        raise ValueError("Input dataset names must have distinct output filenames.")
    config = load_config(Path(config_file))

    results, rows = [], []
    for path in input_paths:
        sensors, labels, metadata = load_sensor_file(path)
        if not sensors.columns.is_unique:
            raise ValueError(f"{path.name} has duplicate sensor names after column normalization.")

        # Keep only the columns listed as physical sensors in the config.
        # This drops operational metrics (Total_Units, Defective_Units, etc.)
        # from every downstream phase — EDA, quality, drift, and evaluation.
        # Only applies when ALL listed columns exist in the file.
        whitelist = get_physical_sensors(config)
        if whitelist and all(c in sensors.columns for c in whitelist):
            sensors = sensors[whitelist]
            metadata = {**metadata, "sensor_columns": list(sensors.columns)}

        _progress(path, 1, f"Loaded {len(sensors):,} rows and {len(sensors.columns):,} sensors")

        eda = run_eda(sensors, labels, metadata)
        _progress(path, 2, f"Computed EDA statistics and {len(eda.figures)} figures")
        validation = validate(sensors, metadata, config)
        _progress(path, 3, f"Checked data quality for {len(validation.quality_score):,} sensors")
        drift = detect_drift(sensors, metadata, config)
        _progress(path, 4, f"Flagged {int(drift.drift_score.gt(0).sum()):,} sensors for drift")
        evaluation = evaluate(validation, drift, labels, metadata)
        _progress(path, 5, f"Evaluated {int(evaluation.actual_attack.notna().sum()):,} labeled rows")

        tuning = tune_thresholds(sensors, evaluation.actual_attack, metadata, config) if tune else None
        if tuning is not None:
            message = tuning if isinstance(tuning, str) else "Compared configured and tuned thresholds on later rows"
            _progress(path, 5, message)
        results.append((eda, validation, drift, evaluation, metadata, sensors, tuning))
        rows.append(comparison_row(metadata, eda, validation, drift, evaluation))

    comparison = pd.DataFrame(rows)
    for path, result in zip(input_paths, results):
        eda, validation, drift, evaluation, metadata, sensors, tuning = result
        write_eda_html(eda, metadata["dataset_name"], output_dir / "eda")
        report, dashboard = generate_report(
            eda, validation, drift, evaluation, metadata, output_dir,
            comparison=comparison, config=config, readings=sensors, tuning=tuning,
        )
        _progress(path, 6, f"Wrote {report} and {dashboard}")

    if len(comparison) > 1:
        cross_path = output_dir / "dataset_comparison.csv"
        write_text(cross_path, comparison.to_csv(index=False))
        print(f"Dataset comparison written to {cross_path}")
    return comparison


def _progress(path: Path, phase: int, message: str) -> None:
    print(f"[Phase {phase}] {path.name} | {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess sensor data quality and drift.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, action="append", help="CSV or Excel file. Repeat to compare datasets.")
    source.add_argument("--watch-dir", type=Path, help="Process the CSV and Excel files currently in this folder.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for reports and dashboards.")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG, help="Thresholds YAML file.")
    parser.add_argument("--tune-thresholds", action="store_true",
                        help="Select drift thresholds on earlier labeled rows and compare them on later rows.")
    args = parser.parse_args()

    try:
        inputs = args.input
        if args.watch_dir is not None:
            inputs = sorted(path for path in args.watch_dir.iterdir()
                            if path.is_file() and not path.name.startswith("~$") and path.suffix.lower() in _INPUT_EXTENSIONS)
        summary = run_pipeline(inputs, args.output_dir, args.config, tune=args.tune_thresholds)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Pipeline error: {error}\n")
    print("\nDataset summary")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}", na_rep="Unavailable"))


if __name__ == "__main__":
    main()
