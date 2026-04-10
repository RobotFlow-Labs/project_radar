"""Radar preprocessing utilities for uDopplerTag-style training/inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    sample_rate_hz: int
    window_seconds: float
    overlap_seconds: float
    stft_fft_size: int
    stft_hop_length: int
    target_height: int
    target_width: int

    @property
    def window_samples(self) -> int:
        return int(round(self.window_seconds * self.sample_rate_hz))

    @property
    def hop_samples(self) -> int:
        overlap = int(round(self.overlap_seconds * self.sample_rate_hz))
        return max(1, self.window_samples - overlap)


def segment_iq(iq: np.ndarray, spec: WindowSpec) -> list[np.ndarray]:
    signal = np.asarray(iq, dtype=np.complex64)
    if signal.ndim != 1:
        raise ValueError("Expected 1D complex I/Q array")
    if signal.size < spec.window_samples:
        pad = spec.window_samples - signal.size
        signal = np.pad(signal, (0, pad), mode="constant")

    windows: list[np.ndarray] = []
    for start in range(0, signal.size - spec.window_samples + 1, spec.hop_samples):
        end = start + spec.window_samples
        windows.append(signal[start:end])
    if not windows:
        windows.append(signal[: spec.window_samples])
    return windows


def stft_complex(iq_window: np.ndarray, fft_size: int, hop_length: int) -> np.ndarray:
    signal = np.asarray(iq_window, dtype=np.complex64)
    if signal.size < fft_size:
        signal = np.pad(signal, (0, fft_size - signal.size), mode="constant")

    win = np.hanning(fft_size).astype(np.float32)
    frames = []
    for start in range(0, signal.size - fft_size + 1, hop_length):
        frame = signal[start : start + fft_size]
        spec = np.fft.fftshift(np.fft.fft(frame * win, n=fft_size))
        frames.append(spec)

    if not frames:
        frame = np.pad(signal, (0, fft_size - signal.size), mode="constant")[:fft_size]
        frames.append(np.fft.fftshift(np.fft.fft(frame * win, n=fft_size)))

    return np.asarray(frames, dtype=np.complex64).T


def to_db_magnitude(stft_matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mag = np.abs(stft_matrix)
    return (20.0 * np.log10(mag + eps)).astype(np.float32)


def resize_2d(matrix: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    src_h, src_w = matrix.shape
    y_idx = np.linspace(0, src_h - 1, target_height).astype(np.int32)
    x_idx = np.linspace(0, src_w - 1, target_width).astype(np.int32)
    return matrix[np.ix_(y_idx, x_idx)]


def normalize_zscore(matrix: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = float(matrix.mean())
    std = float(matrix.std())
    if std < eps:
        return (matrix - mean).astype(np.float32)
    return ((matrix - mean) / std).astype(np.float32)


def preprocess_window(iq_window: np.ndarray, spec: WindowSpec) -> np.ndarray:
    stft = stft_complex(iq_window, spec.stft_fft_size, spec.stft_hop_length)
    db = to_db_magnitude(stft)
    resized = resize_2d(db, spec.target_height, spec.target_width)
    return normalize_zscore(resized)


def build_batch(iq_signal: np.ndarray, spec: WindowSpec) -> np.ndarray:
    windows = segment_iq(iq_signal, spec)
    tensors = [preprocess_window(window, spec) for window in windows]
    x = np.stack(tensors, axis=0)
    return x[:, None, :, :].astype(np.float32)


def to_mlx_layout(x_nchw: np.ndarray) -> np.ndarray:
    return np.transpose(x_nchw, (0, 2, 3, 1)).astype(np.float32)
