"""Tests for manifest-based dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from anima_radar.data import WindowSpec
from anima_radar.dataset import (
    SplitRatios,
    build_window_dataset,
    load_manifest,
    split_entries,
)


def _make_iq_file(path: Path, samples: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    iq = (rng.normal(size=samples) + 1j * rng.normal(size=samples)).astype(np.complex64)
    np.save(path, iq)


def _write_manifest(tmp_path: Path, scenario: str) -> Path:
    manifest = tmp_path / "manifest.jsonl"
    labels = ["00100010", "10100010", "11100000", "00100010", "10100010"]
    lines = []
    for i, label in enumerate(labels):
        rel = f"sample_{i:02d}.npy"
        _make_iq_file(tmp_path / rel, samples=12000, seed=i + 1)
        lines.append(json.dumps({"path": rel, "label": label, "scenario": scenario}))
    manifest.write_text("\n".join(lines))
    return manifest


def test_load_manifest_resolves_paths(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, "outdoor")
    entries = load_manifest(manifest, "outdoor")
    assert len(entries) == 5
    assert all(entry.path.is_file() for entry in entries)
    assert {entry.label for entry in entries} == {"00100010", "10100010", "11100000"}


def test_load_manifest_rejects_unknown_label(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"path": "x.npy", "label": "ZZZZZZZZ", "scenario": "outdoor"}))
    with pytest.raises(ValueError, match="Unknown outdoor label"):
        load_manifest(bad, "outdoor")


def test_split_entries_deterministic(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, "outdoor")
    entries = load_manifest(manifest, "outdoor")
    a = split_entries(entries, SplitRatios(), seed=7)
    b = split_entries(entries, SplitRatios(), seed=7)
    assert [e.path for e in a["train"]] == [e.path for e in b["train"]]
    total = len(a["train"]) + len(a["val"]) + len(a["test"])
    assert total == len(entries)


def test_build_window_dataset_shapes(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, "outdoor")
    entries = load_manifest(manifest, "outdoor")
    spec = WindowSpec(
        sample_rate_hz=6000,
        window_seconds=1.0,
        overlap_seconds=0.5,
        stft_fft_size=256,
        stft_hop_length=64,
        target_height=64,
        target_width=32,
    )
    x, y = build_window_dataset(entries, spec, "outdoor")
    assert x.ndim == 4 and x.shape[1] == 1
    assert x.shape[2] == 64 and x.shape[3] == 32
    assert y.ndim == 1 and y.shape[0] == x.shape[0]
    assert x.dtype == np.float32
    assert y.dtype == np.int64
