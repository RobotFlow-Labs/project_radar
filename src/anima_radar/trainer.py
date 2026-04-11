"""Production training loop for the RADAR uDopplerTag CNN (Torch path).

Implements the ANIMA training_pipeline rules:
- train/val/test split honored externally (pass split arrays in)
- early stopping on val_loss with patience
- cosine annealing LR with linear warmup
- gradient clipping
- best-2 checkpoint retention
- JSON history log + seed persistence
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .device import get_torch_device
from .model_torch import CNNConfig, UDopplerTagCNNTorch


@dataclass
class TrainerConfig:
    input_height: int
    input_width: int
    num_classes: int
    epochs: int = 50
    lr: float = 1e-3
    min_lr: float = 1e-6
    warmup_frac: float = 0.05
    batch_size: int = 32
    dropout: float = 0.5
    fc_hidden: int = 128
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    patience: int = 10
    min_delta: float = 1e-4
    seed: int = 42
    keep_top_k: int = 2
    output_dir: str = "/mnt/artifacts-datai/checkpoints/project_radar"
    log_dir: str = "/mnt/artifacts-datai/logs/project_radar"
    run_name: str = "run"


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float
    val_acc: float
    lr: float
    seconds: float


@dataclass
class TrainerResult:
    best_val_loss: float
    best_epoch: int
    history: list[EpochRecord] = field(default_factory=list)
    checkpoints: list[str] = field(default_factory=list)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _cosine_with_warmup(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_frac: float) -> float:
    warmup_steps = max(1, int(total_steps * warmup_frac))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr + (base_lr - min_lr) * cosine


def _make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator if shuffle else None,
    )


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * yb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += yb.size(0)
    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


def _prune_checkpoints(ckpt_dir: Path, keep_top_k: int) -> list[str]:
    candidates = sorted(ckpt_dir.glob("best_epoch*.pth"))
    if len(candidates) <= keep_top_k:
        return [str(p) for p in candidates]
    for stale in candidates[:-keep_top_k]:
        stale.unlink(missing_ok=True)
    return [str(p) for p in sorted(ckpt_dir.glob("best_epoch*.pth"))]


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: TrainerConfig,
    backend: str = "auto",
) -> TrainerResult:
    _seed_everything(cfg.seed)
    device = get_torch_device(backend)

    ckpt_dir = Path(cfg.output_dir) / cfg.run_name
    log_dir = Path(cfg.log_dir) / cfg.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    model = UDopplerTagCNNTorch(
        CNNConfig(
            input_height=cfg.input_height,
            input_width=cfg.input_width,
            num_classes=cfg.num_classes,
            dropout=cfg.dropout,
            fc_hidden=cfg.fc_hidden,
        )
    ).to(device)

    loader_gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = _make_loader(
        x_train, y_train, cfg.batch_size, shuffle=True, generator=loader_gen
    )
    val_loader = _make_loader(x_val, y_val, cfg.batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    total_steps = max(1, cfg.epochs * max(1, len(train_loader)))
    step = 0
    best_loss = float("inf")
    best_epoch = -1
    plateau = 0
    history: list[EpochRecord] = []
    checkpoints: list[str] = []

    history_path = log_dir / "training_history.json"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_start = time.time()
        running = 0.0
        seen = 0
        current_lr = cfg.lr
        for xb, yb in train_loader:
            current_lr = _cosine_with_warmup(step, total_steps, cfg.lr, cfg.min_lr, cfg.warmup_frac)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()

            running += float(loss.item()) * yb.size(0)
            seen += yb.size(0)
            step += 1

        train_loss = running / max(1, seen)
        val_loss, val_acc = _evaluate(model, val_loader, device, criterion)
        record = EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_acc=val_acc,
            lr=current_lr,
            seconds=time.time() - epoch_start,
        )
        history.append(record)
        print(
            f"[Epoch {epoch}/{cfg.epochs}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={current_lr:.6f}"
        )

        improved = (best_loss - val_loss) > cfg.min_delta
        if improved:
            best_loss = val_loss
            best_epoch = epoch
            plateau = 0
            ckpt_path = ckpt_dir / f"best_epoch{epoch:03d}_val{val_loss:.4f}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "state_dict": model.state_dict(),
                    "config": asdict(cfg),
                    "seed": cfg.seed,
                },
                ckpt_path,
            )
            checkpoints = _prune_checkpoints(ckpt_dir, cfg.keep_top_k)
        else:
            plateau += 1

        history_path.write_text(json.dumps([asdict(r) for r in history], indent=2))

        if plateau >= cfg.patience:
            print(f"Early stopping after {cfg.patience} stagnant epochs at epoch {epoch}")
            break

    return TrainerResult(
        best_val_loss=best_loss,
        best_epoch=best_epoch,
        history=history,
        checkpoints=checkpoints,
    )


def load_checkpoint(path: str | os.PathLike) -> dict[str, Any]:
    return torch.load(str(path), map_location="cpu", weights_only=False)
