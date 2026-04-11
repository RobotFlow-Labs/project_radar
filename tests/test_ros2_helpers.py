"""Pure-Python tests for the ROS2 helper functions (no rclpy required)."""

from __future__ import annotations

import numpy as np
import pytest

from anima_radar.ros2_node import iq_from_interleaved, summarise_prediction


def test_iq_from_interleaved_roundtrip() -> None:
    real = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    imag = np.array([0.5, 0.25, -1.0], dtype=np.float32)
    interleaved = np.empty(real.size * 2, dtype=np.float32)
    interleaved[0::2] = real
    interleaved[1::2] = imag

    iq = iq_from_interleaved(interleaved)
    assert iq.dtype == np.complex64
    assert iq.shape == (3,)
    assert np.allclose(iq.real, real)
    assert np.allclose(iq.imag, imag)


def test_iq_from_interleaved_rejects_odd_length() -> None:
    with pytest.raises(ValueError, match="even length"):
        iq_from_interleaved([1.0, 2.0, 3.0])


def test_summarise_picks_top_confidence() -> None:
    result = {
        "num_windows": 3,
        "predictions": [
            {"window": 0, "class_index": 0, "label": "a", "confidence": 0.2},
            {"window": 1, "class_index": 1, "label": "b", "confidence": 0.7},
            {"window": 2, "class_index": 2, "label": "c", "confidence": 0.1},
        ],
    }
    top = summarise_prediction(result)
    assert top["label"] == "b"
    assert top["confidence"] == pytest.approx(0.7)
    assert top["num_windows"] == 3


def test_summarise_handles_empty() -> None:
    top = summarise_prediction({"num_windows": 0, "predictions": []})
    assert top["label"] is None
    assert top["confidence"] == 0.0
