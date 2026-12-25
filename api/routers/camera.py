"""Saved settings of cameras connected to this computer.

The browser cannot keep them itself: the desktop app starts on a different port
each time, and browser storage is separate for every port.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, Union

from fastapi import APIRouter
from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt

from api import storage

router = APIRouter(prefix="/api/camera", tags=["camera"])
logger = logging.getLogger(__name__)
_lock = threading.Lock()


class CameraSettings(BaseModel):
    camera: str = Field(..., min_length=1, max_length=300, description="Name of the camera")
    settings: Dict[str, Union[StrictBool, StrictInt, StrictFloat, str]]


def _read_all() -> Dict[str, Any]:
    try:
        saved = json.loads(storage.CAMERA_SETTINGS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable camera settings in %s", storage.CAMERA_SETTINGS_FILE)
        return {}
    return saved if isinstance(saved, dict) else {}


@router.get("/settings")
def get_settings(camera: str) -> Dict[str, Any]:
    with _lock:
        return {"settings": _read_all().get(camera, {})}


@router.put("/settings")
def put_settings(request: CameraSettings) -> Dict[str, Any]:
    with _lock:
        saved = _read_all()
        saved[request.camera] = request.settings
        target = storage.CAMERA_SETTINGS_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        os.replace(temporary, target)
    return {"settings": request.settings}
