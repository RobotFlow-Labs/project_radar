"""ROS2 node adapter for RADAR uDopplerTag classification.

This module is import-safe without rclpy installed so unit tests can still
exercise the pure message-building helpers. The ROS2 entry point is only
instantiated if rclpy is importable at runtime (e.g. inside anima-base:jazzy).

Topic contract (subject to fine-tuning against anima-ros2-bridge msgs):

Subscribes:
  /radar/iq      (std_msgs/Float32MultiArray)  flat [N*2] interleaved I/Q
  /radar/scenario (std_msgs/String)             "indoor" or "outdoor"

Publishes:
  /radar/class    (std_msgs/String)            winning label
  /radar/score    (std_msgs/Float32)           softmax confidence
  /radar/status   (std_msgs/String)            last-result summary JSON
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from .serve import InferenceEngine, load_engine


@dataclass
class RadarNodeConfig:
    checkpoint: str
    config_path: str = "configs/default.toml"
    default_scenario: str = "outdoor"
    topic_iq: str = "/radar/iq"
    topic_scenario: str = "/radar/scenario"
    topic_class: str = "/radar/class"
    topic_score: str = "/radar/score"
    topic_status: str = "/radar/status"
    queue_size: int = 10


def iq_from_interleaved(data: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 1 or arr.size % 2 != 0:
        raise ValueError("interleaved I/Q must be a 1D array with even length")
    real = arr[0::2]
    imag = arr[1::2]
    return (real + 1j * imag).astype(np.complex64)


def summarise_prediction(result: dict[str, Any]) -> dict[str, Any]:
    preds = result.get("predictions", [])
    if not preds:
        return {"label": None, "confidence": 0.0, "num_windows": 0}
    top = max(preds, key=lambda p: p["confidence"])
    return {
        "label": top["label"],
        "confidence": top["confidence"],
        "num_windows": result["num_windows"],
    }


def run_node(cfg: RadarNodeConfig) -> None:  # pragma: no cover - requires rclpy
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32, Float32MultiArray, String

    engine = load_engine(cfg.checkpoint, cfg.config_path)

    class RadarClassifier(Node):
        def __init__(self, engine_: InferenceEngine) -> None:
            super().__init__("anima_radar_node")
            self.engine = engine_
            self.scenario = cfg.default_scenario
            self.create_subscription(
                Float32MultiArray, cfg.topic_iq, self._on_iq, cfg.queue_size
            )
            self.create_subscription(
                String, cfg.topic_scenario, self._on_scenario, cfg.queue_size
            )
            self.pub_class = self.create_publisher(String, cfg.topic_class, cfg.queue_size)
            self.pub_score = self.create_publisher(Float32, cfg.topic_score, cfg.queue_size)
            self.pub_status = self.create_publisher(String, cfg.topic_status, cfg.queue_size)

        def _on_scenario(self, msg: String) -> None:
            if msg.data in {"indoor", "outdoor"}:
                self.scenario = msg.data

        def _on_iq(self, msg: Float32MultiArray) -> None:
            try:
                iq = iq_from_interleaved(msg.data)
                result = self.engine.predict(iq, self.scenario)
            except Exception as exc:
                self.get_logger().warning(f"radar inference failed: {exc}")
                return
            top = summarise_prediction(result)
            class_msg = String()
            class_msg.data = top["label"] or ""
            self.pub_class.publish(class_msg)
            score_msg = Float32()
            score_msg.data = float(top["confidence"])
            self.pub_score.publish(score_msg)
            status_msg = String()
            status_msg.data = json.dumps(top)
            self.pub_status.publish(status_msg)

    rclpy.init()
    node = RadarClassifier(engine)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
