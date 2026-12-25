"""Camera service that runs on the Raspberry Pi.

The desktop app connects to it over the local network to show a live preview,
change the camera settings and take full-resolution pictures.

    python camera_server.py

There is no password: only run it on a network you trust.
"""
from __future__ import annotations

import io
import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictBool, StrictFloat, StrictInt

from camera_controls import active_controls, clean_saved, clean_value, describe_controls

HOST = "0.0.0.0"
PORT = 8000
SETTINGS_FILE = Path(__file__).resolve().parent / "camera_settings.json"
PREVIEW_SIZE = (1014, 760)
# Lets a manual exposure of up to one second work in the preview as well.
PREVIEW_FRAME_LIMITS = (100, 1_000_000)

logger = logging.getLogger("microplastic.camera")


class ControlRequest(BaseModel):
    name: str
    value: Union[StrictBool, StrictInt, StrictFloat]


def _open_picamera2():
    from picamera2 import Picamera2

    return Picamera2()


class CameraService:
    def __init__(self, open_camera: Callable[[], Any] = _open_picamera2, settings_file: Path = SETTINGS_FILE):
        self._open_camera = open_camera
        self._settings_file = settings_file
        self._lock = threading.Lock()   # one camera operation at a time
        self._camera: Any = None
        self._values: Dict[str, Any] = {}
        self.model = "Raspberry Pi camera"
        self.size: Optional[tuple] = None
        self.error: Optional[str] = None

    @property
    def ready(self) -> bool:
        return self._camera is not None

    def start(self) -> None:
        camera = None
        try:
            camera = self._open_camera()
            properties = camera.camera_properties
            self.model = str(properties.get("Model", self.model))
            self.size = tuple(camera.sensor_resolution)
            self._values = clean_saved(camera.camera_controls, self._read_settings())
            camera.configure(self._preview_configuration(camera))
            camera.start()
            self._camera = camera
            logger.info("Camera ready: %s %s", self.model, self.size)
        except Exception as exc:  # noqa: BLE001 - shown to the user through /api/status
            self.error = str(exc) or type(exc).__name__
            logger.exception("Could not start the camera")
            if camera is not None:
                camera.close()

    def stop(self) -> None:
        with self._lock:
            if self._camera is not None:
                self._camera.stop()
                self._camera.close()
                self._camera = None

    # Changing the camera mode resets its controls to those in the
    # configuration, so the user's settings have to be part of both.
    def _preview_configuration(self, camera: Any) -> Any:
        return camera.create_preview_configuration(
            main={"size": PREVIEW_SIZE},
            controls={"FrameDurationLimits": PREVIEW_FRAME_LIMITS, **active_controls(self._values)},
        )

    def controls(self) -> list:
        with self._lock:
            return describe_controls(self._require().camera_controls, self._values)

    def set_control(self, name: str, value: Any) -> list:
        with self._lock:
            camera = self._require()
            values = {**self._values, name: clean_value(camera.camera_controls, name, value)}
            if values.get("AeEnable") is False and self._values.get("AeEnable", True):
                # Manual exposure starts from what auto exposure had chosen.
                metadata = camera.capture_metadata()
                current = {key: metadata[key] for key in ("ExposureTime", "AnalogueGain") if key in metadata}
                values.update(clean_saved(camera.camera_controls, current))
            camera.set_controls(active_controls(values))
            self._values = values
            self._write_settings()
            return describe_controls(camera.camera_controls, values)

    def preview(self) -> bytes:
        with self._lock:
            output = io.BytesIO()
            self._require().capture_file(output, format="jpeg")
            return output.getvalue()

    def capture(self) -> bytes:
        """Take one picture at the sensor's full resolution."""
        with self._lock:
            camera = self._require()
            still = camera.create_still_configuration(
                main={"size": self.size}, controls=active_controls(self._values)
            )
            output = io.BytesIO()
            try:
                camera.switch_mode_and_capture_file(still, output, format="jpeg")
            finally:
                camera.switch_mode(self._preview_configuration(camera))
            return output.getvalue()

    def _require(self) -> Any:
        if self._camera is None:
            raise RuntimeError(self.error or "The camera is not ready")
        return self._camera

    def _read_settings(self) -> Any:
        try:
            return json.loads(self._settings_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            logger.warning("Ignoring unreadable camera settings in %s", self._settings_file)
            return {}

    def _write_settings(self) -> None:
        try:
            self._settings_file.write_text(json.dumps(self._values, indent=2), encoding="utf-8")
        except OSError:
            logger.warning("Could not save the camera settings", exc_info=True)


def create_app(service: CameraService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.start()
        yield
        service.stop()

    app = FastAPI(title="Microplastic Analyzer camera service", lifespan=lifespan)
    # The desktop app is served from another address (127.0.0.1 and a changing port).
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
        expose_headers=["X-Capture-Width", "X-Capture-Height"],
    )

    def failed(exc: Exception, status: int = 503) -> JSONResponse:
        logger.warning("Camera request failed: %s", exc)
        return JSONResponse({"error": str(exc)}, status_code=status)

    @app.get("/api/status")
    def status():
        width, height = service.size or (None, None)
        return {
            "camera_connected": service.ready, "camera_model": service.model,
            "resolution": {"width": width, "height": height},
            "ready": service.ready, "error": service.error,
        }

    @app.get("/api/controls")
    def controls():
        try:
            return {"controls": service.controls()}
        except Exception as exc:  # noqa: BLE001
            return failed(exc)

    @app.post("/api/controls")
    def set_control(request: ControlRequest):
        try:
            return {"controls": service.set_control(request.name, request.value)}
        except ValueError as exc:
            return failed(exc, 400)
        except Exception as exc:  # noqa: BLE001
            return failed(exc)

    @app.get("/api/preview")
    def preview():
        try:
            return Response(service.preview(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        except Exception as exc:  # noqa: BLE001
            return failed(exc)

    @app.post("/api/capture")
    def capture():
        try:
            picture = service.capture()
        except Exception as exc:  # noqa: BLE001
            return failed(exc)
        width, height = service.size
        return Response(picture, media_type="image/jpeg", headers={
            "X-Capture-Width": str(width), "X-Capture-Height": str(height),
        })

    return app


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(CameraService()), host=HOST, port=PORT)
