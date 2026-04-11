"""FastAPI inference server for the RADAR uDopplerTag CNN.

The server loads a single checkpoint on startup (either a Torch .pth or a
safetensors file paired with an ExportSpec) and exposes:

- GET  /health      liveness + backend + checkpoint metadata
- POST /predict     run inference on a batch of I/Q segments

Classifier inputs are complex I/Q signals; the server runs the paper's
windowing + STFT pipeline before model forward.

This module is intentionally lazy about FastAPI imports so unit tests
can exercise the pure Python helpers without pulling in uvicorn.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import RadarConfig, load_config
from .data import WindowSpec, preprocess_window, segment_iq
from .export import ExportSpec, build_model_from_spec, load_safetensors_into, load_torch_checkpoint
from .labels import labels_for_scenario

CHECKPOINT_ENV = "RADAR_CHECKPOINT"
SPEC_ENV = "RADAR_SPEC_JSON"
CONFIG_ENV = "RADAR_CONFIG"

MAX_IQ_SAMPLES = 2_000_000  # ~330s at 6kHz; prevents unbounded /predict payloads


@dataclass
class InferenceEngine:
    model: torch.nn.Module
    spec: ExportSpec
    config: RadarConfig
    checkpoint_path: str

    def window_spec(self, scenario: str) -> WindowSpec:
        section = self.config.data.indoor if scenario == "indoor" else self.config.data.outdoor
        return WindowSpec(
            sample_rate_hz=section.sample_rate_hz,
            window_seconds=section.window_seconds,
            overlap_seconds=section.overlap_seconds,
            stft_fft_size=section.stft_fft_size,
            stft_hop_length=section.stft_hop_length,
            target_height=section.target_height,
            target_width=section.target_width,
        )

    def predict(self, iq_complex: np.ndarray, scenario: str) -> dict[str, Any]:
        scenario_name = scenario.strip().lower()
        if scenario_name not in {"indoor", "outdoor"}:
            raise ValueError("scenario must be 'indoor' or 'outdoor'")
        labels = labels_for_scenario(scenario_name)

        spec = self.window_spec(scenario_name)
        windows = segment_iq(iq_complex, spec)
        features = np.stack([preprocess_window(w, spec) for w in windows], axis=0)
        tensor = torch.from_numpy(features[:, None, :, :].astype(np.float32))

        with torch.no_grad():
            logits = self.model(tensor).cpu().numpy()

        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=1, keepdims=True)
        pred_idx = probs.argmax(axis=1)

        return {
            "num_windows": int(logits.shape[0]),
            "num_classes": int(logits.shape[1]),
            "predictions": [
                {
                    "window": i,
                    "class_index": int(pred_idx[i]),
                    "label": labels[int(pred_idx[i])],
                    "confidence": float(probs[i, pred_idx[i]]),
                }
                for i in range(len(pred_idx))
            ],
        }


def _load_spec_from_payload(payload: dict[str, Any]) -> ExportSpec:
    spec_data = payload.get("spec")
    if not spec_data:
        raise ValueError("Checkpoint missing 'spec' metadata; retrain or supply RADAR_SPEC_JSON")
    return ExportSpec(**spec_data)


def load_engine(
    checkpoint: str | Path,
    config_path: str | Path = "configs/default.toml",
    spec_override: ExportSpec | None = None,
) -> InferenceEngine:
    cfg = load_config(config_path)
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    suffix = ckpt_path.suffix.lower()
    if suffix == ".safetensors":
        if spec_override is None:
            raise ValueError(
                "safetensors checkpoints require ExportSpec via spec_override or RADAR_SPEC_JSON"
            )
        model = build_model_from_spec(spec_override)
        load_safetensors_into(model, ckpt_path)
        spec = spec_override
    else:
        model, spec = load_torch_checkpoint(ckpt_path)
    model.eval()
    return InferenceEngine(model=model, spec=spec, config=cfg, checkpoint_path=str(ckpt_path))


def create_app() -> "Any":
    import json

    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    checkpoint = os.environ.get(CHECKPOINT_ENV)
    if not checkpoint:
        raise RuntimeError(f"Set {CHECKPOINT_ENV}=<path/to/ckpt> before starting the server")
    config_path = os.environ.get(CONFIG_ENV, "configs/default.toml")
    spec_override: ExportSpec | None = None
    spec_json = os.environ.get(SPEC_ENV)
    if spec_json:
        spec_override = ExportSpec(**json.loads(spec_json))

    engine = load_engine(checkpoint, config_path, spec_override)
    app = FastAPI(title="ANIMA RADAR", version="0.2.0")

    class PredictRequest(BaseModel):
        scenario: str
        iq_real: list[float]
        iq_imag: list[float]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "module": "project_radar",
            "checkpoint": engine.checkpoint_path,
            "input_shape": [engine.spec.input_height, engine.spec.input_width],
            "num_classes": engine.spec.num_classes,
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        if len(req.iq_real) != len(req.iq_imag):
            raise HTTPException(status_code=400, detail="iq_real and iq_imag length mismatch")
        if len(req.iq_real) > MAX_IQ_SAMPLES:
            raise HTTPException(
                status_code=413,
                detail=f"iq length {len(req.iq_real)} exceeds MAX_IQ_SAMPLES={MAX_IQ_SAMPLES}",
            )
        iq = np.asarray(req.iq_real, dtype=np.float32) + 1j * np.asarray(
            req.iq_imag, dtype=np.float32
        )
        try:
            return engine.predict(iq.astype(np.complex64), req.scenario)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
