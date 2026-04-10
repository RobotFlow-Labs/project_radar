"""Minimal training utilities for RADAR Torch path."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .device import get_torch_device
from .model_torch import CNNConfig, UDopplerTagCNNTorch


@dataclass(frozen=True)
class TrainConfig:
    input_height: int
    input_width: int
    num_classes: int
    epochs: int = 3
    lr: float = 0.001
    batch_size: int = 32
    dropout: float = 0.5
    fc_hidden: int = 128


@dataclass
class TrainResult:
    final_loss: float
    steps: int


def train_torch(x: np.ndarray, y: np.ndarray, cfg: TrainConfig, backend: str = "auto") -> TrainResult:
    device = get_torch_device(backend)

    model = UDopplerTagCNNTorch(
        CNNConfig(
            input_height=cfg.input_height,
            input_width=cfg.input_width,
            num_classes=cfg.num_classes,
            dropout=cfg.dropout,
            fc_hidden=cfg.fc_hidden,
        )
    ).to(device)

    ds = TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    last = 0.0
    steps = 0
    model.train()
    for _ in range(cfg.epochs):
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            last = float(loss.detach().cpu().item())
            steps += 1

    return TrainResult(final_loss=last, steps=steps)
