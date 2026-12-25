"""
Microplastic Analyzer API

Run locally with:  ./.venv/bin/python3 run_api.py
Interactive docs:   http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import List

# Allow `import src...` / `import config...` the same way the GUI entry point does.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Library code logs via logging (not print); default to INFO, override with
# LOG_LEVEL=DEBUG to see the detailed segmentation/calibration traces.
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.model_registry import IMPORT_DIR, InvalidModelError, registry
from api.routers import analyze, benchmark, calibration, camera, generate
from api.schemas import HealthResponse, LoadModelRequest, LoadModelResponse, ModelInfo
from api.storage import REPORTS_DIR

app = FastAPI(
    title="Microplastic Analyzer API",
    version="0.1.0",
    description="REST API wrapping the Quick/Deep/ML analysis pipeline for a web frontend.",
)

# Default to common local dev server ports (Vite/CRA); adjust before deploying off localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", "http://127.0.0.1:3000",
        "http://localhost:5173", "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")

app.include_router(analyze.router)
app.include_router(benchmark.router)
app.include_router(generate.router)
app.include_router(calibration.router)
app.include_router(camera.router)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@app.on_event("startup")
def _load_default_model() -> None:
    if os.environ.get("MICROPLASTIC_LAZY_MODEL") == "1":
        logging.getLogger(__name__).info("Skipping default YOLO preload; model will load on first ML request.")
        return
    try:
        registry.load()
    except FileNotFoundError:
        # /api/health reports yolo_loaded=False; /api/analyze(method=ml) returns 503 until a model exists.
        pass
    except Exception:
        # A missing ML package or an unreadable default model must not stop the
        # whole app: Quick/Deep still work and another model can be loaded.
        logging.getLogger(__name__).exception("Could not preload the default YOLO model")


@app.get("/api/models", response_model=List[ModelInfo])
def list_models() -> List[ModelInfo]:
    return [ModelInfo(name=name, path=str(path)) for name, path in registry.available.items()]


@app.post("/api/models/load", response_model=LoadModelResponse)
def load_model(request: LoadModelRequest) -> LoadModelResponse:
    if request.name not in registry.available:
        raise HTTPException(status_code=404, detail=f"unknown model {request.name!r}")
    try:
        registry.load(request.name)
    except Exception as exc:
        logging.getLogger(__name__).exception("Could not load model %s", request.name)
        raise HTTPException(status_code=500, detail=f"Could not load {request.name}: {exc}") from exc
    return LoadModelResponse(active_model=request.name)


@app.post("/api/models/import", response_model=LoadModelResponse)
async def import_model(request: Request, filename: str) -> LoadModelResponse:
    """Store the .pt file sent as the raw request body and make it the active model.

    Loading a .pt file runs code stored in it, so other websites open in the
    user's browser must not be able to reach this route. Requiring this content
    type makes browsers ask for CORS permission first (a form post would not),
    and the host check stops a foreign domain that resolves to this machine.
    """
    if request.url.hostname not in ("127.0.0.1", "localhost"):
        raise HTTPException(status_code=403, detail="Models can only be imported on the computer running the app")
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(status_code=415, detail="send the model file as application/octet-stream")
    if not filename.lower().endswith(".pt"):
        raise HTTPException(status_code=400, detail="Choose a YOLO model file ending in .pt")

    IMPORT_DIR.mkdir(parents=True, exist_ok=True)
    # Same folder as the final location, so storing it is a rename, not a copy.
    with tempfile.NamedTemporaryFile(dir=IMPORT_DIR, prefix="importing_", suffix=".pt", delete=False) as upload:
        temp_path = Path(upload.name)
    try:
        with temp_path.open("wb") as upload:
            async for chunk in request.stream():
                upload.write(chunk)
        name = await run_in_threadpool(registry.import_model, filename, temp_path)
    except InvalidModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ImportError, OSError) as exc:
        logging.getLogger(__name__).exception("Could not import model %s", filename)
        raise HTTPException(status_code=500, detail=f"Could not import {filename}: {exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)
    return LoadModelResponse(active_model=name)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        yolo_loaded=registry.analyzer is not None,
        active_model=registry.active_name,
        available_models=[ModelInfo(name=name, path=str(path)) for name, path in registry.available.items()],
    )


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
