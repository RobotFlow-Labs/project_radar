import numpy as np
import torch

from anima_radar.model_torch import CNNConfig, UDopplerTagCNNTorch


def test_torch_model_output_shape() -> None:
    cfg = CNNConfig(input_height=400, input_width=59, num_classes=7)
    model = UDopplerTagCNNTorch(cfg)
    x = torch.randn(3, 1, 400, 59)
    y = model(x)
    assert tuple(y.shape) == (3, 7)


def test_torch_model_eval_determinism() -> None:
    cfg = CNNConfig(input_height=400, input_width=59, num_classes=7)
    model = UDopplerTagCNNTorch(cfg)
    model.eval()
    x = torch.randn(1, 1, 400, 59)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    assert np.allclose(y1.numpy(), y2.numpy())
