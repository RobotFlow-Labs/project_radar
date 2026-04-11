"""Manifest-backed I/Q radar dataset for uDopplerTag training.

A manifest is a JSONL file where every line describes ONE I/Q recording:

    {"path": "indoor/0001.npy", "label": "00000010", "scenario": "indoor"}

Paths are resolved relative to the manifest's parent directory. Each sample
is loaded as a complex64 array and segmented into windows with the
paper-aligned `WindowSpec`. Splits are derived deterministically from a
seeded hash of the relative path so results are reproducible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Literal

import numpy as np

from .data import WindowSpec, preprocess_window, segment_iq
from .labels import labels_for_scenario

Scenario = Literal["indoor", "outdoor"]
Split = Literal["train", "val", "test"]


@dataclass(frozen=True)
class ManifestEntry:
    path: Path
    label: str
    scenario: Scenario


@dataclass(frozen=True)
class SplitRatios:
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"SplitRatios must sum to 1.0, got {total}")


def _iter_manifest_lines(manifest_path: Path) -> Iterator[dict]:
    with manifest_path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid manifest JSON at {manifest_path}:{lineno}: {exc.msg}"
                ) from exc


def load_manifest(manifest_path: str | Path, scenario: Scenario) -> list[ManifestEntry]:
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    base = manifest.parent
    labels = set(labels_for_scenario(scenario))

    entries: list[ManifestEntry] = []
    for record in _iter_manifest_lines(manifest):
        entry_scenario = record.get("scenario", scenario)
        if entry_scenario != scenario:
            continue
        label = str(record.get("label", ""))
        if label not in labels:
            raise ValueError(
                f"Unknown {scenario} label '{label}' in manifest {manifest}"
            )
        rel = str(record.get("path", ""))
        if not rel:
            raise ValueError(f"Manifest entry missing 'path' in {manifest}")
        entries.append(
            ManifestEntry(
                path=(base / rel).resolve(),
                label=label,
                scenario=scenario,
            )
        )

    if not entries:
        raise ValueError(f"Manifest {manifest} has no entries for scenario {scenario}")
    return entries


def _split_key(rel_path: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{rel_path}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_entries(
    entries: Iterable[ManifestEntry],
    ratios: SplitRatios,
    seed: int = 42,
) -> dict[Split, list[ManifestEntry]]:
    ordered = sorted(entries, key=lambda e: str(e.path))
    buckets: dict[Split, list[ManifestEntry]] = {"train": [], "val": [], "test": []}
    train_cut = ratios.train
    val_cut = ratios.train + ratios.val
    for entry in ordered:
        key = _split_key(str(entry.path), seed)
        if key < train_cut:
            buckets["train"].append(entry)
        elif key < val_cut:
            buckets["val"].append(entry)
        else:
            buckets["test"].append(entry)
    return buckets


def _load_iq(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix in {".bin", ".raw"}:
        arr = np.fromfile(path, dtype=np.complex64)
    else:
        raise ValueError(f"Unsupported I/Q file extension: {path.suffix}")
    if np.iscomplexobj(arr):
        return arr.astype(np.complex64, copy=False)
    if arr.ndim == 2 and arr.shape[-1] == 2:
        return (arr[..., 0] + 1j * arr[..., 1]).astype(np.complex64)
    raise ValueError(f"Cannot interpret {path} as complex I/Q (shape={arr.shape})")


def build_window_dataset(
    entries: Iterable[ManifestEntry],
    spec: WindowSpec,
    scenario: Scenario,
) -> tuple[np.ndarray, np.ndarray]:
    """Load every entry, window it, and return (X[N,1,H,W], y[N])."""
    labels = labels_for_scenario(scenario)
    label_to_idx = {label: i for i, label in enumerate(labels)}

    features: list[np.ndarray] = []
    targets: list[int] = []
    for entry in entries:
        iq = _load_iq(entry.path)
        windows = segment_iq(iq, spec)
        class_idx = label_to_idx[entry.label]
        for window in windows:
            features.append(preprocess_window(window, spec))
            targets.append(class_idx)

    if not features:
        raise RuntimeError("No windows produced from manifest entries")

    x = np.stack(features, axis=0)[:, None, :, :].astype(np.float32)
    y = np.asarray(targets, dtype=np.int64)
    return x, y
