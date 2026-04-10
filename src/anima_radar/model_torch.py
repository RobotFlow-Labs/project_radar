"""Torch implementation of the uDopplerTag CNN."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CNNConfig:
    input_height: int
    input_width: int
    num_classes: int
    dropout: float = 0.5
    fc_hidden: int = 128


class UDopplerTagCNNTorch(nn.Module):
    def __init__(self, cfg: CNNConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(p=cfg.dropout)

        feat_h = cfg.input_height // 8
        feat_w = cfg.input_width // 8
        self._flatten_dim = 128 * feat_h * feat_w

        self.fc1 = nn.Linear(self._flatten_dim, cfg.fc_hidden)
        self.fc2 = nn.Linear(cfg.fc_hidden, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.dropout(x)

        x = self.pool(torch.relu(self.conv2(x)))
        x = self.dropout(x)

        x = self.pool(torch.relu(self.conv3(x)))
        x = self.dropout(x)

        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
