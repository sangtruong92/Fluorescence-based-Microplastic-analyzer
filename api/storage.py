"""Folders the app writes to.

A packaged .exe unpacks into a temp folder that is deleted on exit, so anything
worth keeping goes to the user's own data folder there.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

USER_DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MicroplasticAnalyzer"

if getattr(sys, "frozen", False):
    REPORTS_DIR = USER_DATA_DIR / "benchmark_results"
else:
    REPORTS_DIR = Path(__file__).resolve().parent.parent / "benchmark_results"

CAMERA_SETTINGS_FILE = USER_DATA_DIR / "camera_settings.json"
