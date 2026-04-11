"""Tests for checkpoint save/load and ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from anima_radar.export import (
    ExportSpec,
    build_model_from_spec,
    export_onnx,
    load_safetensors_into,
    load_torch_checkpoint,
    save_safetensors,
    save_torch_checkpoint,
)


def _spec() -> ExportSpec:
    return ExportSpec(input_height=24, input_width=16, num_classes=4)


def test_torch_checkpoint_roundtrip(tmp_path: Path) -> None:
    spec = _spec()
    model = build_model_from_spec(spec)
    path = save_torch_checkpoint(model, spec, tmp_path / "ckpt.pth")
    assert path.exists()

    loaded, loaded_spec = load_torch_checkpoint(path)
    assert loaded_spec == spec
    for (k1, v1), (k2, v2) in zip(
        model.state_dict().items(), loaded.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.allclose(v1, v2)


def test_safetensors_roundtrip(tmp_path: Path) -> None:
    spec = _spec()
    model = build_model_from_spec(spec)
    path = save_safetensors(model, tmp_path / "weights.safetensors")
    assert path.exists()

    fresh = build_model_from_spec(spec)
    load_safetensors_into(fresh, path)
    for (_, v1), (_, v2) in zip(
        model.state_dict().items(), fresh.state_dict().items(), strict=True
    ):
        assert torch.allclose(v1, v2)


def test_onnx_export_valid(tmp_path: Path) -> None:
    spec = _spec()
    model = build_model_from_spec(spec)
    onnx_path = export_onnx(model, spec, tmp_path / "model.onnx")
    assert onnx_path.exists()

    import onnx

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    input_dim = proto.graph.input[0].type.tensor_type.shape.dim
    assert input_dim[0].dim_param == "batch"
    assert input_dim[2].dim_value == spec.input_height
    assert input_dim[3].dim_value == spec.input_width


def test_dummy_forward_matches_torch(tmp_path: Path) -> None:
    spec = _spec()
    model = build_model_from_spec(spec)
    dummy = torch.from_numpy(np.zeros((2, 1, spec.input_height, spec.input_width), dtype=np.float32))
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (2, spec.num_classes)
