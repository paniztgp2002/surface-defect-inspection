"""FastAPI service: classify a tile image and decide whether it can pass without a human inspector."""

from __future__ import annotations

import io
import json
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import UnidentifiedImageError

from defect_inspection.preprocess import load_image, softmax, to_array

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
# A tile passes automatically only if the model is at least this sure it is defect-free.
PASS_THRESHOLD = float(os.getenv("PASS_THRESHOLD", "0.9"))
MAX_UPLOAD_BYTES = 5_000_000


@lru_cache
def get_model() -> tuple[ort.InferenceSession, dict]:
    info_path, onnx_path = MODEL_DIR / "model_info.json", MODEL_DIR / "defect_classifier.onnx"
    if not onnx_path.exists():
        raise RuntimeError(f"No model at {onnx_path}. Train and export one first (see README).")
    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]), json.loads(info_path.read_text())


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        get_model()
    except RuntimeError:
        pass  # /health reports it
    yield


app = FastAPI(title="Surface Defect Inspection", version="0.1.0", lifespan=lifespan)
app.mount("/samples", StaticFiles(directory=ROOT / "static" / "samples"), name="samples")


class ClassScore(BaseModel):
    label: str
    probability: float


class InspectionOut(BaseModel):
    predicted: str
    probability_defect_free: float
    decision: str
    scores: list[ClassScore]
    model: str
    latency_ms: float


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": (MODEL_DIR / "defect_classifier.onnx").exists(), "pass_threshold": PASS_THRESHOLD}


@app.get("/samples-index")
def samples_index():
    """Test-set images shipped for the demo, with their true labels."""
    path = ROOT / "static" / "samples" / "index.json"
    return json.loads(path.read_text()) if path.exists() else []


@app.post("/inspect", response_model=InspectionOut)
async def inspect(image: UploadFile = File(...)) -> InspectionOut:
    data = await image.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 5 MB")
    try:
        picture = load_image(io.BytesIO(data))
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=422, detail="Not a readable image") from error
    try:
        session, info = get_model()
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    start = time.perf_counter()
    batch = to_array(picture, info["image_size"])[None].astype(np.float32)
    probabilities = softmax(session.run(None, {"image": batch})[0])[0]
    classes = info["classes"]
    ok_probability = float(probabilities[classes.index(info["ok_class"])])
    order = np.argsort(probabilities)[::-1]
    return InspectionOut(
        predicted=classes[int(order[0])],
        probability_defect_free=round(ok_probability, 4),
        decision="pass" if ok_probability >= PASS_THRESHOLD else "send_to_inspector",
        scores=[ClassScore(label=classes[i], probability=round(float(probabilities[i]), 4)) for i in order],
        model=info["model"],
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )
