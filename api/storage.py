"""Folders the app writes to.

A packaged .exe unpacks into a temp folder that is deleted on exit, so anything
worth keeping goes to the user's own data folder there.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

USER_DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MicroplasticAnalyzer"

if getattr(sys, "frozen", False):
    REPORTS_DIR = USER_DATA_DIR / "benchmark_results"
    DATASETS_DIR = USER_DATA_DIR / "datasets"
else:
    REPORTS_DIR = Path(__file__).resolve().parent.parent / "benchmark_results"
    DATASETS_DIR = Path(__file__).resolve().parent.parent / "data"

CAMERA_SETTINGS_FILE = USER_DATA_DIR / "camera_settings.json"
CALIBRATION_FILE = USER_DATA_DIR / "calibration.json"


def read_json(path: Path) -> Any:
    """Content of a settings file, or None when it is missing or damaged."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable settings file %s", path)
        return None


def write_json(path: Path, content: Any) -> None:
    """Replace a settings file in one step, so a crash cannot leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2), encoding="utf-8")
    os.replace(temporary, path)
