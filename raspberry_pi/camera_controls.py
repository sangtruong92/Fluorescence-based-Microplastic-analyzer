"""Describe, validate and restore the Picamera2 controls a camera supports.

Pure functions without a Picamera2 import, so they can be tested on any PC.
`available` is Picamera2's `camera_controls`: {name: (minimum, maximum, default)}.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

SWITCHES = {"AeEnable": "Auto exposure", "AwbEnable": "Auto white balance"}
FOCUS_MODES = {0: "Manual", 1: "Auto", 2: "Continuous"}
NUMBERS = {
    "ExposureTime": "Exposure time (µs)",
    "AnalogueGain": "Analogue gain",
    "Brightness": "Brightness",
    "Contrast": "Contrast",
    "Saturation": "Saturation",
    "Sharpness": "Sharpness",
    "LensPosition": "Manual focus position",
}
# These only take effect while the other control has the given value.
REQUIRES = {
    "ExposureTime": {"name": "AeEnable", "value": False},
    "AnalogueGain": {"name": "AeEnable", "value": False},
    "LensPosition": {"name": "AfMode", "value": 0},
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _limits(available: Mapping[str, Any], name: str) -> Optional[tuple]:
    """Return (minimum, maximum, default), or None if the driver reports no usable range."""
    entry = available.get(name)
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        return None
    minimum, maximum = entry[:2]
    if not (_is_number(minimum) and _is_number(maximum)) or minimum >= maximum:
        return None
    default = entry[2] if len(entry) > 2 and _is_number(entry[2]) else minimum
    return minimum, maximum, min(max(default, minimum), maximum)


def _whole_numbers(limits: tuple) -> bool:
    return all(isinstance(value, int) for value in limits)


def describe_controls(available: Mapping[str, Any], values: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """List the supported controls in the form the web interface draws."""
    described: List[Dict[str, Any]] = []
    for name, label in SWITCHES.items():
        if name in available:
            entry = available[name]
            default = bool(entry[2]) if len(entry) > 2 and entry[2] is not None else True
            described.append({"name": name, "label": label, "type": "switch", "value": values.get(name, default)})

    focus = _limits(available, "AfMode")
    if focus:
        described.append({
            "name": "AfMode", "label": "Focus mode", "type": "choice",
            "value": values.get("AfMode", focus[2]),
            "options": [
                {"value": mode, "label": FOCUS_MODES.get(mode, str(mode))}
                for mode in range(int(focus[0]), int(focus[1]) + 1)
            ],
        })

    for name, label in NUMBERS.items():
        limits = _limits(available, name)
        if not limits:
            continue
        control = {
            "name": name, "label": label, "type": "number",
            "min": limits[0], "max": limits[1],
            "step": 1 if _whole_numbers(limits) else 0.01,
            "value": values.get(name, limits[2]),
        }
        requirement = REQUIRES.get(name)
        if requirement and requirement["name"] in available:
            control["requires"] = requirement
        described.append(control)
    return described


def clean_value(available: Mapping[str, Any], name: str, value: Any) -> Any:
    """Return a value the camera can take, or raise ValueError."""
    if name in SWITCHES and name in available:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true or false")
        return value
    if name == "AfMode" or name in NUMBERS:
        limits = _limits(available, name)
        if limits:
            if not _is_number(value):
                raise ValueError(f"{name} must be a number")
            value = min(max(value, limits[0]), limits[1])
            return int(round(value)) if _whole_numbers(limits) else float(value)
    raise ValueError(f"This camera has no {name} control")


def clean_saved(available: Mapping[str, Any], saved: Any) -> Dict[str, Any]:
    """Keep the saved settings this camera still accepts."""
    cleaned: Dict[str, Any] = {}
    for name, value in (saved.items() if isinstance(saved, dict) else ()):
        try:
            cleaned[name] = clean_value(available, name, value)
        except ValueError:
            continue
    return cleaned


def active_controls(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Leave out values that would fight an automatic mode (e.g. ExposureTime during auto exposure)."""
    return {
        name: value for name, value in values.items()
        if name not in REQUIRES
        or REQUIRES[name]["name"] not in values
        or values[REQUIRES[name]["name"]] == REQUIRES[name]["value"]
    }
