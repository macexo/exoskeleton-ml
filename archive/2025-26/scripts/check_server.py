"""
Replay a real test trial through the inference server before deploying it.

Converts a 100 Hz test trial to the Pi's layout (rad, rad/s, Pi angle order),
sends 187-sample windows to /predict_msgpack in-process, and checks that the
response matches running the model on the training-format window directly.
Also prints RMSE against the trial's labels in Nm/kg.

Usage (from archive/2025-26, after export_onnx.py):
    uv run --with fastapi --with msgpack --with httpx scripts/check_server.py
"""

import argparse
import sys
from pathlib import Path

import msgpack
import numpy as np
import onnxruntime as ort
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from exoskeleton_ml.data import ExoskeletonDataset  # noqa: E402
from scripts import server  # noqa: E402

KEYS = ["hip_left", "hip_right", "knee_left", "knee_right"]


def model_to_pi_window(window: np.ndarray) -> np.ndarray:
    """Inverse of server.pi_to_model_input before normalization: deg -> rad, Pi angle order."""
    x = window[:, server.PI_TO_MODEL_COLS]
    x[:, server.GYRO_COLS] /= server.RAD_TO_DEG
    x[:, server.ANGLE_COLS] /= server.RAD_TO_DEG
    return x


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    server.MODEL_PATH = str(args.model_dir / "model.onnx")
    server.STATS_PATH = str(args.model_dir / "normalization_stats.json")
    stats = server.load_stats(Path(server.STATS_PATH))
    session = ort.InferenceSession(server.MODEL_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    cfg = OmegaConf.load(ROOT / "configs/data/phase1.yaml")
    dataset = ExoskeletonDataset(
        hf_repo=cfg.hf_repo,
        cache_dir=cfg.cache_dir,
        participants=list(cfg.splits.test),
        normalize=False,
        downsample_factor=cfg.preprocessing.downsample_factor,
    )
    # First trial with no missing labels and room for several windows
    trial = next(
        t for t in (dataset[i] for i in range(len(dataset)))
        if t["target_valid"].all() and t["sequence_length"] >= 3 * server.WINDOW_SIZE
    )
    inputs = trial["inputs"].numpy()
    targets = trial["targets"].numpy()
    print(f"Trial: {trial['participant']}/{trial['trial_name']} ({len(inputs)} samples at 100 Hz)")

    max_diff = 0.0
    errors = []
    with TestClient(server.app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        for end in range(server.WINDOW_SIZE, len(inputs) + 1, 10):
            window = inputs[end - server.WINDOW_SIZE : end]

            body = msgpack.packb(model_to_pi_window(window).ravel().tolist(), use_single_float=True)
            resp = client.post("/predict_msgpack", content=body)
            resp.raise_for_status()
            result = msgpack.unpackb(resp.content, raw=False)
            served = np.array([result[k] for k in KEYS]) / server.BODY_MASS_KG  # back to Nm/kg

            normalized = (window - stats["inputs_mean"]) / (stats["inputs_std"] + 1e-8)
            out = session.run(None, {input_name: normalized[np.newaxis].astype(np.float32)})[0]
            expected = server.denormalize_output(out[0, -1], stats)

            max_diff = max(max_diff, float(np.abs(served - expected).max()))
            errors.append(served - targets[end - 1])

    rmse = np.sqrt(np.mean(np.square(errors), axis=0))
    print(f"Windows checked: {len(errors)}")
    print(f"Max server vs direct difference: {max_diff:.2e} Nm/kg")
    print("RMSE vs labels (Nm/kg): " + ", ".join(f"{k} {v:.3f}" for k, v in zip(KEYS, rmse)))
    assert max_diff < 1e-3, "Server output does not match the model on training-format input"
    print("✅ Server conversion matches training preprocessing")


if __name__ == "__main__":
    main()
