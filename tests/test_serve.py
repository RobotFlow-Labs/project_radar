"""Tests for the RADAR inference engine helpers (FastAPI app not required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from anima_radar.export import ExportSpec, save_safetensors, save_torch_checkpoint, build_model_from_spec
from anima_radar.serve import load_engine


def _outdoor_spec() -> ExportSpec:
    return ExportSpec(input_height=400, input_width=59, num_classes=7)


def test_load_engine_from_pth(tmp_path: Path) -> None:
    spec = _outdoor_spec()
    model = build_model_from_spec(spec)
    ckpt = save_torch_checkpoint(model, spec, tmp_path / "ckpt.pth")

    engine = load_engine(ckpt, config_path="configs/default.toml")
    assert engine.spec == spec
    rng = np.random.default_rng(0)
    samples = 6000 * 3
    iq = (rng.normal(size=samples) + 1j * rng.normal(size=samples)).astype(np.complex64)
    result = engine.predict(iq, "outdoor")
    assert result["num_windows"] >= 1
    assert result["num_classes"] == 7
    for pred in result["predictions"]:
        assert 0.0 <= pred["confidence"] <= 1.0


def test_load_engine_safetensors_requires_spec(tmp_path: Path) -> None:
    spec = _outdoor_spec()
    model = build_model_from_spec(spec)
    st = save_safetensors(model, tmp_path / "w.safetensors")
    with pytest.raises(ValueError, match="safetensors"):
        load_engine(st, config_path="configs/default.toml")

    engine = load_engine(st, config_path="configs/default.toml", spec_override=spec)
    assert engine.spec == spec


def test_load_engine_rejects_bad_scenario(tmp_path: Path) -> None:
    spec = _outdoor_spec()
    model = build_model_from_spec(spec)
    ckpt = save_torch_checkpoint(model, spec, tmp_path / "ckpt.pth")
    engine = load_engine(ckpt, config_path="configs/default.toml")
    iq = np.zeros(6000, dtype=np.complex64)
    with pytest.raises(ValueError, match="scenario"):
        engine.predict(iq, "garage")
