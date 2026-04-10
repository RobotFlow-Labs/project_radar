"""Backend-aware model factory for RADAR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .device import get_backend, get_torch_device
from .model_torch import CNNConfig as TorchConfig
from .model_torch import UDopplerTagCNNTorch


@dataclass(frozen=True)
class ModelSpec:
    input_height: int
    input_width: int
    num_classes: int
    dropout: float = 0.5
    fc_hidden: int = 128


@dataclass
class ModelBundle:
    backend: str
    model: Any


def build_model(spec: ModelSpec, backend: str = "auto") -> ModelBundle:
    resolved = get_backend(backend)
    if resolved == "mlx":
        from .model_mlx import CNNConfigMLX, UDopplerTagCNNMLX

        mlx_model = UDopplerTagCNNMLX(
            CNNConfigMLX(
                input_height=spec.input_height,
                input_width=spec.input_width,
                num_classes=spec.num_classes,
                dropout=spec.dropout,
                fc_hidden=spec.fc_hidden,
            )
        )
        mlx_model.eval()
        return ModelBundle(backend="mlx", model=mlx_model)

    import torch

    torch_model = UDopplerTagCNNTorch(
        TorchConfig(
            input_height=spec.input_height,
            input_width=spec.input_width,
            num_classes=spec.num_classes,
            dropout=spec.dropout,
            fc_hidden=spec.fc_hidden,
        )
    )
    torch_model.eval()
    torch_model.to(get_torch_device(resolved))
    return ModelBundle(backend=resolved, model=torch_model)


def predict_logits(bundle: ModelBundle, x: np.ndarray) -> np.ndarray:
    if bundle.backend == "mlx":
        import mlx.core as mx

        logits = bundle.model(mx.array(x))
        return np.asarray(logits)

    import torch

    with torch.no_grad():
        tensor = torch.from_numpy(x.astype(np.float32))
        tensor = tensor.to(get_torch_device(bundle.backend))
        logits = bundle.model(tensor)
        return logits.detach().cpu().numpy()
