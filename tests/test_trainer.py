"""Smoke tests for the RADAR production training loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from anima_radar.trainer import TrainerConfig, train_model


def _toy_dataset(n: int, num_classes: int, h: int, w: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 1, h, w)).astype(np.float32)
    y = rng.integers(0, num_classes, size=n).astype(np.int64)
    return x, y


def test_trainer_runs_and_saves(tmp_path: Path) -> None:
    h, w, classes = 24, 16, 3
    x_train, y_train = _toy_dataset(24, classes, h, w, seed=1)
    x_val, y_val = _toy_dataset(12, classes, h, w, seed=2)

    cfg = TrainerConfig(
        input_height=h,
        input_width=w,
        num_classes=classes,
        epochs=2,
        lr=1e-3,
        batch_size=8,
        patience=5,
        keep_top_k=1,
        output_dir=str(tmp_path / "ckpt"),
        log_dir=str(tmp_path / "logs"),
        run_name="unit",
    )

    result = train_model(x_train, y_train, x_val, y_val, cfg, backend="cpu")
    assert len(result.history) == 2
    history_json = tmp_path / "logs" / "unit" / "training_history.json"
    assert history_json.exists()
    ckpts = list((tmp_path / "ckpt" / "unit").glob("best_epoch*.pth"))
    assert len(ckpts) >= 1


def test_trainer_early_stops(tmp_path: Path) -> None:
    h, w, classes = 16, 16, 2
    x, y = _toy_dataset(16, classes, h, w, seed=3)
    cfg = TrainerConfig(
        input_height=h,
        input_width=w,
        num_classes=classes,
        epochs=20,
        lr=1e-3,
        batch_size=4,
        patience=2,
        min_delta=1e9,
        keep_top_k=1,
        output_dir=str(tmp_path / "ckpt"),
        log_dir=str(tmp_path / "logs"),
        run_name="stop",
    )
    result = train_model(x, y, x, y, cfg, backend="cpu")
    assert len(result.history) <= cfg.patience + 2
