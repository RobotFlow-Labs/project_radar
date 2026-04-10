"""Evaluation helpers for synthetic-SNR robustness sweeps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    false_positive_rate_macro: float


def add_awgn_at_snr(x: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    generator = rng or np.random.default_rng(0)
    signal_power = float(np.mean(x.astype(np.float64) ** 2)) + 1e-12
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = generator.normal(0.0, np.sqrt(noise_power), size=x.shape)
    return (x + noise).astype(np.float32)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=False):
        cm[int(t), int(p)] += 1
    return cm


def metrics_from_confusion(cm: np.ndarray) -> ClassificationMetrics:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    tn = cm.sum().astype(np.float64) - (tp + fp + fn)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp), where=(fp + tn) > 0)

    accuracy = float(tp.sum() / max(1.0, float(cm.sum())))
    return ClassificationMetrics(
        accuracy=accuracy,
        precision_macro=float(precision.mean()),
        recall_macro=float(recall.mean()),
        f1_macro=float(f1.mean()),
        false_positive_rate_macro=float(fpr.mean()),
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> ClassificationMetrics:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    return metrics_from_confusion(cm)
