"""Loads YOLO model weights once per process and keeps the active selection.

Avoids reloading a multi-hundred-MB checkpoint on every request; ultralytics/
torch model objects are not guaranteed thread-safe for concurrent inference,
so callers share one instance and the API is expected to run with a single
worker for now (see docs/development_changelog.md "Open items").
"""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional

from src.analysis.ml_benchmark_analyzer import MLBenchmarkAnalyzer

MODELS_DIR = Path(__file__).resolve().parent.parent / "src" / "ml"

# A packaged .exe unpacks src/ml into a temp folder that is deleted on exit, so
# imported weights have to live somewhere permanent there.
if getattr(sys, "frozen", False):
    IMPORT_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MicroplasticAnalyzer" / "models"
else:
    IMPORT_DIR = MODELS_DIR

# Tasks whose results carry the bounding boxes MLBenchmarkAnalyzer reads.
SUPPORTED_TASKS = ("detect", "segment")

logger = logging.getLogger(__name__)


class InvalidModelError(ValueError):
    """The supplied file is not a YOLO model this app can use."""


def discover_models() -> Dict[str, Path]:
    """Return {folder_name: best.pt path} for every bundled or imported <name>/best.pt."""
    return {
        child.name: child / "best.pt"
        for folder in dict.fromkeys((IMPORT_DIR, MODELS_DIR))
        if folder.exists()
        for child in sorted(folder.iterdir())
        if child.is_dir() and (child / "best.pt").exists()
    }


class ModelRegistry:
    def __init__(self) -> None:
        self._models = discover_models()
        self._load_lock = threading.Lock()
        self._active_name: Optional[str] = None
        self._yolo_model = None
        self._analyzer: Optional[MLBenchmarkAnalyzer] = None

    @property
    def available(self) -> Dict[str, Path]:
        return self._models

    @property
    def active_name(self) -> Optional[str]:
        return self._active_name

    def load(self, name: Optional[str] = None) -> MLBenchmarkAnalyzer:
        """Load (or reuse) a model by folder name; defaults to yolo26m_v2 if present."""
        if name is None:
            name = "yolo26m_v2" if "yolo26m_v2" in self._models else next(iter(self._models), None)
        if name is None:
            raise FileNotFoundError(f"no YOLO weights found under {MODELS_DIR}")
        if name not in self._models:
            raise FileNotFoundError(f"unknown model {name!r}; available: {list(self._models)}")
        # Requests can arrive on different threads; never swap models halfway.
        with self._load_lock:
            if self._analyzer is not None and self._active_name == name:
                return self._analyzer

            from ultralytics import YOLO  # deferred: optional heavy dependency

            self._yolo_model = YOLO(str(self._models[name]))
            self._analyzer = MLBenchmarkAnalyzer(self._yolo_model)
            self._active_name = name
            return self._analyzer

    def import_model(self, filename: str, source: Path) -> str:
        """Validate the .pt file at `source`, store it as a new model and make it active.

        Nothing is stored, and the active model stays as it was, if the file is
        not usable. Returns the name the model was stored under.
        """
        from ultralytics import YOLO  # deferred: optional heavy dependency

        with self._load_lock:
            try:
                yolo_model = YOLO(str(source))
            except Exception as exc:
                logger.exception("Could not read imported model %s", filename)
                reason = str(exc).replace(str(source), filename)
                raise InvalidModelError(f"{filename} is not a usable YOLO model: {reason}") from exc
            if yolo_model.task not in SUPPORTED_TASKS:
                raise InvalidModelError(
                    f"{filename} is a YOLO '{yolo_model.task}' model; a detection or segmentation model is needed"
                )

            name = self._unused_name(Path(filename).stem)
            target = IMPORT_DIR / name / "best.pt"
            target.parent.mkdir(parents=True)
            try:
                os.replace(source, target)
            except OSError:
                target.parent.rmdir()
                raise

            self._models = {**self._models, name: target}
            self._yolo_model = yolo_model
            self._analyzer = MLBenchmarkAnalyzer(yolo_model)
            self._active_name = name
            return name

    def _unused_name(self, stem: str) -> str:
        """Folder-safe version of `stem`, numbered if that name is taken."""
        base = re.sub(r"[^\w.-]+", "_", stem).strip("._") or "model"
        name, number = base, 2
        while name in self._models or (IMPORT_DIR / name).exists():
            name, number = f"{base}_{number}", number + 1
        return name

    @property
    def analyzer(self) -> Optional[MLBenchmarkAnalyzer]:
        return self._analyzer


registry = ModelRegistry()
