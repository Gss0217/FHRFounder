"""Local FHR visualization demo with deterministic synthetic inputs and model."""
import math
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
TASK = "synthetic"
app = FastAPI(title="FHR visualization demo")


class PredictionRequest(BaseModel):
    task_id: str
    signal: list[float] = Field(min_length=100, max_length=5000)


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/tasks")
def tasks():
    return {"tasks": [{"id": TASK, "display_name": "合成信号演示", "task_type": "binary",
                       "clinical_features": []}]}


@app.get("/static/samples/index.json")
def sample_index():
    return {TASK: [{"file": "example.json"}]}


@app.get("/static/samples/synthetic/example.json")
def sample():
    signal = [
        round(140 + 3 * math.sin(i / 8) + 2 * math.sin(i / 19)
              - 23 * math.exp(-((i - 760) / 75) ** 2), 2)
        for i in range(1200)
    ]
    return {"signal": signal}


@app.post("/api/predict")
def predict(request: PredictionRequest):
    if request.task_id != TASK:
        raise HTTPException(404, "Unknown task")
    if any(not math.isfinite(value) or abs(value) > 1000 for value in request.signal):
        raise HTTPException(422, "Signal values must be finite and within ±1000")

    # One fixed 1-D convolution, a ReLU, global average pooling and a linear head.
    # The gradient of the logit at each activation is constant and positive.
    # Consequently, normalized Grad-CAM is the normalized activation map.
    signal = request.signal
    padded = [signal[0]] * 4 + signal + [signal[-1]] * 4
    activation = [
        max(0.0, (135 - sum(padded[i:i + 9]) / 9) / 20)
        for i in range(len(signal))
    ]
    logit = 12 * sum(activation) / len(activation) - 0.5
    peak = max(activation)
    return {
        "task_type": "binary",
        "probability": 1 / (1 + math.exp(-logit)),
        "signal": signal,
        "cam": [value / peak if peak else 0.0 for value in activation],
    }
