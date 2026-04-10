"""Inference orchestration for RADAR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RadarConfig
from .data import WindowSpec, build_batch, to_mlx_layout
from .labels import labels_for_scenario
from .model import ModelSpec, build_model, predict_logits


@dataclass
class InferenceResult:
    logits: np.ndarray
    probabilities: np.ndarray
    pred_indices: np.ndarray
    pred_labels: list[str]
    backend: str


def _window_spec_from_config(cfg: RadarConfig, scenario: str) -> WindowSpec:
    section = cfg.data.indoor if scenario == "indoor" else cfg.data.outdoor
    return WindowSpec(
        sample_rate_hz=section.sample_rate_hz,
        window_seconds=section.window_seconds,
        overlap_seconds=section.overlap_seconds,
        stft_fft_size=section.stft_fft_size,
        stft_hop_length=section.stft_hop_length,
        target_height=section.target_height,
        target_width=section.target_width,
    )


def predict_from_iq(
    iq_signal: np.ndarray,
    cfg: RadarConfig,
    scenario: str,
    backend: str = "auto",
) -> InferenceResult:
    scenario_name = scenario.strip().lower()
    if scenario_name not in {"indoor", "outdoor"}:
        raise ValueError("scenario must be 'indoor' or 'outdoor'")

    labels = labels_for_scenario(scenario_name)
    spec = _window_spec_from_config(cfg, scenario_name)
    x_nchw = build_batch(iq_signal, spec)

    bundle = build_model(
        ModelSpec(
            input_height=spec.target_height,
            input_width=spec.target_width,
            num_classes=len(labels),
            dropout=cfg.training.dropout,
            fc_hidden=cfg.training.fc_hidden,
        ),
        backend=backend,
    )

    model_input = to_mlx_layout(x_nchw) if bundle.backend == "mlx" else x_nchw
    logits = predict_logits(bundle, model_input)

    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)

    pred_idx = probs.argmax(axis=1)
    pred_labels = [labels[i] for i in pred_idx]

    return InferenceResult(
        logits=logits,
        probabilities=probs,
        pred_indices=pred_idx,
        pred_labels=pred_labels,
        backend=bundle.backend,
    )
