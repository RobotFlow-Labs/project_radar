"""Checkpoint + export utilities for the RADAR uDopplerTag CNN.

Supported formats:
- Torch .pth  (native state_dict with config)
- safetensors (weights only, portable across frameworks)
- ONNX        (dynamic batch dimension for serving)

TensorRT conversion is expected to happen on a GPU host via `trtexec`;
the ONNX artifact produced here is the exact input for that step, so the
full `pth -> safetensors -> ONNX -> TRT fp16 -> TRT fp32` pipeline can be
completed post-training without re-exporting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from .model_torch import CNNConfig, UDopplerTagCNNTorch


@dataclass(frozen=True)
class ExportSpec:
    input_height: int
    input_width: int
    num_classes: int
    dropout: float = 0.5
    fc_hidden: int = 128
    opset: int = 17


def build_model_from_spec(spec: ExportSpec) -> UDopplerTagCNNTorch:
    model = UDopplerTagCNNTorch(
        CNNConfig(
            input_height=spec.input_height,
            input_width=spec.input_width,
            num_classes=spec.num_classes,
            dropout=spec.dropout,
            fc_hidden=spec.fc_hidden,
        )
    )
    model.eval()
    return model


def save_torch_checkpoint(model: UDopplerTagCNNTorch, spec: ExportSpec, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "spec": asdict(spec),
        },
        out,
    )
    return out


def load_torch_checkpoint(path: str | Path) -> tuple[UDopplerTagCNNTorch, ExportSpec]:
    payload: dict[str, Any] = torch.load(str(path), map_location="cpu", weights_only=False)
    spec_data = payload["spec"]
    spec = ExportSpec(**spec_data)
    model = build_model_from_spec(spec)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, spec


def save_safetensors(model: UDopplerTagCNNTorch, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save(tensors, str(out))
    return out


def load_safetensors_into(model: UDopplerTagCNNTorch, path: str | Path) -> UDopplerTagCNNTorch:
    tensors = safetensors_load(str(path))
    model.load_state_dict(tensors)
    model.eval()
    return model


def export_onnx(
    model: UDopplerTagCNNTorch,
    spec: ExportSpec,
    path: str | Path,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 1, spec.input_height, spec.input_width, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["input"],
        output_names=["logits"],
        opset_version=spec.opset,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    return out


def verify_onnx_parity(
    model: UDopplerTagCNNTorch,
    spec: ExportSpec,
    onnx_path: str | Path,
    atol: float = 1e-4,
) -> float:
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dep
        raise RuntimeError("onnxruntime is required for ONNX parity verification") from exc

    rng = np.random.default_rng(11)
    dummy = rng.normal(size=(2, 1, spec.input_height, spec.input_width)).astype(np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(dummy)).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(["logits"], {"input": dummy})[0]
    max_abs = float(np.max(np.abs(torch_out - onnx_out)))
    if max_abs > atol:
        raise AssertionError(f"ONNX parity failed: max_abs_error={max_abs} > {atol}")
    return max_abs
