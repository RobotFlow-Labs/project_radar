"""Typed configuration loader for RADAR module."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

from pydantic import BaseModel, Field


class ProjectMeta(BaseModel):
    name: str = "anima_radar"
    codename: str = "RADAR"
    wave: int = 10
    theme: str = "WARDOG"


class PaperConfig(BaseModel):
    title: str
    arxiv_id: str
    github: str = "None"


class ComputeConfig(BaseModel):
    backend: Literal["auto", "mlx", "cuda", "cpu"] = "auto"
    batch_size_mlx: int = 8
    batch_size_cuda: int = 32
    batch_size_cpu: int = 8


class YOLO26Config(BaseModel):
    model: str = "yolo26m.pt"
    finetuned: str = "yolo26m-uav.pt"
    imgsz: int = 640


class RadarWindowConfig(BaseModel):
    sample_rate_hz: int = 6000
    window_seconds: float
    overlap_seconds: float
    stft_fft_size: int = 512
    stft_hop_length: int = 64
    target_height: int
    target_width: int


class DataConfig(BaseModel):
    indoor: RadarWindowConfig = Field(
        default_factory=lambda: RadarWindowConfig(
            window_seconds=1.54,
            overlap_seconds=0.77,
            target_height=332,
            target_width=59,
        )
    )
    outdoor: RadarWindowConfig = Field(
        default_factory=lambda: RadarWindowConfig(
            window_seconds=2.0,
            overlap_seconds=1.0,
            target_height=400,
            target_width=59,
        )
    )


class TrainingConfig(BaseModel):
    epochs: int = 50
    lr: float = 0.001
    optimizer: str = "adam"
    dropout: float = 0.5
    fc_hidden: int = 128
    num_classes_indoor: int = 43
    num_classes_outdoor: int = 7


class PathConfig(BaseModel):
    dataset_volume: str
    papers: str


class RadarConfig(BaseModel):
    project: ProjectMeta
    paper: PaperConfig
    compute: ComputeConfig
    yolo26: YOLO26Config
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    paths: PathConfig


def load_config(path: str | Path = "configs/default.toml") -> RadarConfig:
    config_path = Path(path)
    with config_path.open("rb") as fh:
        raw = tomllib.load(fh)
    return RadarConfig.model_validate(raw)
