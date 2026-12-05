"""Load and validate global and sensor-specific threshold settings."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Thresholds:
    value_range: tuple[float, float] = (-5.0, 5.0)
    missing_tolerance_pct: float = 5.0
    zscore_window: int = 50
    zscore_threshold: float = 3.0
    iqr_baseline_pct: float = 20.0
    iqr_multiplier: float = 1.5
    cusum_sensitivity: float = 5.0


_KNOWN_TOP_LEVEL_KEYS = {"global", "per_sensor", "physical_sensors"}


def load_config(path: Path) -> dict:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if config is None:
        config = {}
    resolve_thresholds(config, ())
    return config


def physical_sensors(config: dict) -> list[str]:
    """Return the ordered whitelist of physical sensor column names.

    When the key is absent or empty the pipeline uses whatever numeric columns
    the ingestion layer returns — i.e. no filtering is applied.
    """
    raw = config.get("physical_sensors") or []
    if not isinstance(raw, list) or not all(isinstance(s, str) for s in raw):
        raise ValueError("physical_sensors must be a list of column-name strings.")
    return raw


def resolve_thresholds(config: dict, sensors) -> dict[str, Thresholds]:
    if not isinstance(config, dict) or set(config) - _KNOWN_TOP_LEVEL_KEYS:
        raise ValueError("Threshold config must contain only global and per_sensor settings.")
    global_settings = config.get("global", {})
    overrides = config.get("per_sensor")
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("per_sensor must map sensor names to threshold settings.")
    defaults = _parse_settings(global_settings, Thresholds(), "global")
    parsed = {name: _parse_settings(settings, defaults, str(name)) for name, settings in overrides.items()}
    return {sensor: parsed.get(sensor, defaults) for sensor in sensors}


def _parse_settings(settings: dict | None, defaults: Thresholds, name: str) -> Thresholds:
    if settings is None:
        return defaults
    fields_by_name = {field.name for field in fields(Thresholds)}
    if not isinstance(settings, dict) or set(settings) - fields_by_name:
        raise ValueError(f"Invalid threshold settings for {name}.")
    values = {key: settings.get(key, getattr(defaults, key)) for key in fields_by_name}
    limits = values["value_range"]
    if (
        not isinstance(limits, (list, tuple)) or len(limits) != 2
        or not all(_number(limit) for limit in limits) or limits[0] >= limits[1]
    ):
        raise ValueError(f"value_range for {name} must have two ordered finite bounds.")
    values["value_range"] = tuple(limits)
    window = values["zscore_window"]
    if type(window) is not int or window < 2:
        raise ValueError(f"zscore_window for {name} must be an integer of at least 2.")

    for key in ("zscore_threshold", "iqr_multiplier", "cusum_sensitivity"):
        if not _number(values[key]) or values[key] <= 0:
            raise ValueError(f"{key} for {name} must be a positive finite number.")
    for key in ("missing_tolerance_pct", "iqr_baseline_pct"):
        value = values[key]
        if not _number(value) or not 0 <= value <= 100 or (key == "iqr_baseline_pct" and value == 0):
            raise ValueError(f"{key} for {name} must be a valid percentage.")
    return Thresholds(**values)


def _number(value) -> bool:
    return type(value) in (float, int) and isfinite(value)
