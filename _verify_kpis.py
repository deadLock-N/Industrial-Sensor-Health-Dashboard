"""Verify all dashboard KPI values match raw data calculations."""
from pathlib import Path
import pandas as pd
from src.ingestion import load_sensor_file
from src.thresholds import load_config, resolve_thresholds, physical_sensors as get_physical_sensors
from src.drift_detector import detect_drift
from src.validator import validate
from src.evaluator import evaluate

config = load_config(Path("config/thresholds.yaml"))
sensors, labels, meta = load_sensor_file("industrial_drift_combined_1000.csv")

# Apply whitelist exactly as pipeline.py does
whitelist = get_physical_sensors(config)
print("Whitelist:", whitelist)
print("Sensors before filter:", sensors.columns.tolist())
if whitelist and all(c in sensors.columns for c in whitelist):
    sensors = sensors[whitelist]
    meta = {**meta, "sensor_columns": list(sensors.columns)}
print("Sensors after filter :", sensors.columns.tolist())
print("Rows:", len(sensors))
print()

thresholds = resolve_thresholds(config, sensors.columns.tolist())
validation = validate(sensors, thresholds, config)
drift = detect_drift(sensors, meta, config)
result = evaluate(validation, drift, labels, meta)

print("=== QUALITY SCORE ===")
print(validation.quality_score.round(2).to_string())
print("Mean quality score:", round(validation.quality_score.mean(), 2))

print()
print("=== DRIFT SCORE ===")
print(drift.drift_score.round(2).to_string())
print("Mean drift score:", round(drift.drift_score.mean(), 2))

print()
print("=== F1 SCORES ===")
for m, v in result.f1.items():
    print(f"  {m}: {round(v, 4) if v is not None else 'N/A'}")

print()
attack_total = int(result.actual_attack.sum())
known_total  = int(result.actual_attack.notna().sum())
attack_pct   = 100 * attack_total / known_total
print("=== ATTACK % ===")
print(f"  {attack_pct:.1f}%  ({attack_total} / {known_total})")

print()
print("=== CONFUSION MATRIX ===")
print(result.confusion_matrix.to_string())

print()
print("=== DASHBOARD KPI EXPECTED VALUES ===")
print(f"  Rows:              1,000")
print(f"  Sensors:           {len(sensors.columns)}")
print(f"  Failure-labeled:   {attack_pct:.1f}%")
print(f"  Mean quality:      {validation.quality_score.mean():.1f} / 100")
print(f"  Mean drift:        {drift.drift_score.mean():.1f} / 100")
print(f"  Combined F1:       {result.f1['combined']:.3f}")
