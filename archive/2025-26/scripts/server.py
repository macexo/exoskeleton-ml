"""
FastAPI inference server for the exoskeleton TCN model.

Runs on the Raspberry Pi. The C++ control system sends a POST request to
/predict with a full (187, 28) window of sensor data and receives 4 motor
torque predictions in response.

Usage:
    uvicorn scripts.server:app --host 0.0.0.0 --port 8000
    uvicorn scripts.server:app --host 127.0.0.1 --port 8000  # localhost only

Dependencies (not in pyproject.toml, install on Pi):
    pip install fastapi uvicorn[standard] onnxruntime numpy msgpack

Input shape:  (1, WINDOW_SIZE, 28)  — WINDOW_SIZE defaults to 187 for standard TCN
Output shape: (1, WINDOW_SIZE, 4)   — server returns only the final timestep's 4 values

Units:
    The Pi sends gyro in rad/s and joint angles in rad, ordered
    [hip_l, knee_l, hip_r, knee_r]. The model was trained on deg/s and deg,
    ordered [hip_l, hip_r, knee_l, knee_r], z-scored with the training stats.
    pi_to_model_input() converts between the two. The model predicts Nm/kg;
    responses are that times BODY_MASS_KG, which the Pi treats as Nm (scaled
    by ASSIST_SCALE, clamped to 7 Nm).
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import time

import msgpack
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH = "outputs/model.onnx"
STATS_PATH = "outputs/normalization_stats.json"

# Must match the effective receptive field of the deployed model variant:
#   tcn_pi (kernel=4, 5 layers): 187, the Pi's WINDOW_LEN
WINDOW_SIZE = 187
FEATURE_COUNT = 28  # 24 IMU + 4 joint angles
OUTPUT_COUNT = 4    # hip_l, hip_r, knee_l, knee_r  (Nm/kg)

# Multiplies the Nm/kg predictions before they are returned.
BODY_MASS_KG = 1.0 # pilot mass (45 kg = 100 lb); 1.0 returns Nm/kg

# Pi window layout -> training layout (see pi_inference_loop.py and prepare_hf_dataset.py)
GYRO_COLS = [3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23]
ANGLE_COLS = [24, 25, 26, 27]
# Swaps knee_l (25) and hip_r (26); the same permutation converts back
PI_TO_MODEL_COLS = list(range(24)) + [24, 26, 25, 27]
RAD_TO_DEG = 180.0 / np.pi

# ---------------------------------------------------------------------------
# App lifespan: load model once at startup
# ---------------------------------------------------------------------------

_session: ort.InferenceSession | None = None
_input_name: str | None = None
_stats: dict[str, np.ndarray] | None = None


def load_stats(stats_path: Path) -> dict[str, np.ndarray]:
    """Load the training normalization stats as float32 arrays."""
    with open(stats_path) as f:
        stats = json.load(f)
    return {
        "inputs_mean": np.array(stats["inputs"]["mean"], dtype=np.float32),
        "inputs_std": np.array(stats["inputs"]["std"], dtype=np.float32),
        "targets_mean": np.array(stats["targets"]["mean"], dtype=np.float32),
        "targets_std": np.array(stats["targets"]["std"], dtype=np.float32),
    }


def pi_to_model_input(window: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """Convert a (T, 28) Pi window to the normalized layout the model was trained on."""
    x = window[:, PI_TO_MODEL_COLS]  # reorder angles (copies)
    x[:, GYRO_COLS] *= RAD_TO_DEG
    x[:, ANGLE_COLS] *= RAD_TO_DEG
    # Same formula as ExoskeletonDataset.__getitem__
    x = (x - stats["inputs_mean"]) / (stats["inputs_std"] + 1e-8)
    return x.astype(np.float32)


def denormalize_output(preds: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """Convert z-scored model outputs back to Nm/kg."""
    return preds * (stats["targets_std"] + 1e-8) + stats["targets_mean"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _session, _input_name, _stats

    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise RuntimeError(f"Model file not found: {model_path.resolve()}")
    stats_path = Path(STATS_PATH)
    if not stats_path.exists():
        raise RuntimeError(f"Normalization stats not found: {stats_path.resolve()}")

    print(f"Loading ONNX model: {model_path.resolve()}")
    _session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    _input_name = _session.get_inputs()[0].name
    _stats = load_stats(stats_path)
    print(f"Model loaded. Input: '{_input_name}' | Expected shape: (1, {WINDOW_SIZE}, {FEATURE_COUNT})")
    print(f"Normalization stats loaded: {stats_path.resolve()}")

    yield

    _session = None
    _input_name = None
    _stats = None
    print("Server shutting down.")


app = FastAPI(
    title="Exoskeleton TCN Inference Server",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    # List of WINDOW_SIZE rows, each with FEATURE_COUNT values, in the Pi's layout.
    # Sends: {"window": [[f0..f27], [f0..f27], ...]}  (187 rows)
    window: Annotated[
        list[list[float]],
        Field(description=f"Sensor window: {WINDOW_SIZE} timesteps × {FEATURE_COUNT} features"),
    ]

    @model_validator(mode="after")
    def validate_shape(self) -> "PredictRequest":
        rows = len(self.window)
        if rows != WINDOW_SIZE:
            raise ValueError(f"Expected {WINDOW_SIZE} timesteps, got {rows}")
        for i, row in enumerate(self.window):
            if len(row) != FEATURE_COUNT:
                raise ValueError(
                    f"Timestep {i}: expected {FEATURE_COUNT} features, got {len(row)}"
                )
        return self


class PredictResponse(BaseModel):
    # Torque predictions for the 4 joints at the latest timestep (Nm/kg * BODY_MASS_KG)
    hip_left: float
    hip_right: float
    knee_left: float
    knee_right: float
    inference_ms: float  # ONNX session.run() time only, excludes HTTP/JSON overhead


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _run_inference(window: np.ndarray) -> tuple[np.ndarray, float]:
    """Shared inference logic. Input is a raw Pi window shaped (WINDOW_SIZE, FEATURE_COUNT)."""
    model_input = pi_to_model_input(window, _stats)[np.newaxis, ...]  # type: ignore[arg-type]
    t0 = time.perf_counter()
    outputs = _session.run(None, {_input_name: model_input})  # type: ignore[index]
    inference_ms = (time.perf_counter() - t0) * 1000
    preds = denormalize_output(outputs[0][0, -1, :], _stats)  # type: ignore[arg-type]
    return preds * BODY_MASS_KG, inference_ms


@app.get("/health")
def health() -> dict[str, str]:
    """Quick liveness check — the Pi loop polls this on startup."""
    if _session is None or _stats is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if _session is None or _input_name is None or _stats is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_array = np.array(req.window, dtype=np.float32)
    preds, inference_ms = _run_inference(input_array)

    return PredictResponse(
        hip_left=float(preds[0]),
        hip_right=float(preds[1]),
        knee_left=float(preds[2]),
        knee_right=float(preds[3]),
        inference_ms=round(inference_ms, 3),
    )


@app.post("/predict_msgpack")
async def predict_msgpack(request: Request) -> Response:
    """
    Msgpack endpoint for lower-overhead inference.

    Request body:  msgpack-encoded flat list of 187*28=5236 float32 values (row-major)
    Response body: msgpack-encoded dict {hip_left, hip_right, knee_left, knee_right, inference_ms}
    """
    if _session is None or _input_name is None or _stats is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    raw = await request.body()
    flat = msgpack.unpackb(raw, raw=False)
    input_array = np.array(flat, dtype=np.float32).reshape(WINDOW_SIZE, FEATURE_COUNT)
    preds, inference_ms = _run_inference(input_array)

    result = {
        "hip_left": float(preds[0]),
        "hip_right": float(preds[1]),
        "knee_left": float(preds[2]),
        "knee_right": float(preds[3]),
        "inference_ms": round(inference_ms, 3),
    }
    return Response(content=msgpack.packb(result), media_type="application/x-msgpack")
