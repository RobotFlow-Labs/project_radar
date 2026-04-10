"""Torch/MLX parity utilities for dual-compute validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .model_torch import CNNConfig, UDopplerTagCNNTorch

if TYPE_CHECKING:
    from .model_mlx import UDopplerTagCNNMLX


@dataclass(frozen=True)
class ParityReport:
    max_abs_error: float
    mean_abs_error: float
    shape: tuple[int, ...]


def _copy_torch_to_mlx(torch_model: UDopplerTagCNNTorch, mlx_model: UDopplerTagCNNMLX) -> None:
    import mlx.core as mx

    with_weights = [
        (torch_model.conv1, mlx_model.conv1),
        (torch_model.conv2, mlx_model.conv2),
        (torch_model.conv3, mlx_model.conv3),
    ]
    for t_layer, m_layer in with_weights:
        m_layer.weight = mx.array(t_layer.weight.detach().cpu().numpy().transpose(0, 2, 3, 1))
        m_layer.bias = mx.array(t_layer.bias.detach().cpu().numpy())

    mlx_model.fc1.weight = mx.array(torch_model.fc1.weight.detach().cpu().numpy())
    mlx_model.fc1.bias = mx.array(torch_model.fc1.bias.detach().cpu().numpy())
    mlx_model.fc2.weight = mx.array(torch_model.fc2.weight.detach().cpu().numpy())
    mlx_model.fc2.bias = mx.array(torch_model.fc2.bias.detach().cpu().numpy())


def compare_torch_mlx(
    batch_nchw: np.ndarray,
    input_height: int,
    input_width: int,
    num_classes: int,
    atol: float = 1e-4,
) -> ParityReport:
    import mlx.core as mx
    import torch
    from .model_mlx import CNNConfigMLX, UDopplerTagCNNMLX

    torch.manual_seed(13)
    np.random.seed(13)

    torch_model = UDopplerTagCNNTorch(
        CNNConfig(input_height=input_height, input_width=input_width, num_classes=num_classes)
    )
    torch_model.eval()

    mlx_model = UDopplerTagCNNMLX(
        CNNConfigMLX(input_height=input_height, input_width=input_width, num_classes=num_classes)
    )
    mlx_model.eval()

    _copy_torch_to_mlx(torch_model, mlx_model)

    x_torch = torch.from_numpy(batch_nchw.astype(np.float32))
    with torch.no_grad():
        y_torch = torch_model(x_torch).detach().cpu().numpy()

    x_mlx = np.transpose(batch_nchw, (0, 2, 3, 1))
    y_mlx = np.asarray(mlx_model(mx.array(x_mlx)))

    diff = np.abs(y_torch - y_mlx)
    report = ParityReport(
        max_abs_error=float(diff.max()),
        mean_abs_error=float(diff.mean()),
        shape=tuple(y_torch.shape),
    )
    if report.max_abs_error > atol:
        raise AssertionError(
            f"Torch/MLX parity failed: max_abs_error={report.max_abs_error:.6f}, atol={atol:.6f}"
        )
    return report
