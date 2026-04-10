"""Dual-compute backend utilities for RADAR.

Backends:
- mlx: Apple Silicon runtime
- cuda: NVIDIA CUDA runtime via torch
- cpu: torch CPU fallback
"""

from __future__ import annotations

import os
from dataclasses import dataclass

_VALID_BACKENDS = {"auto", "mlx", "cuda", "cpu"}


@dataclass(frozen=True)
class BackendRuntime:
    backend: str
    source: str


class BackendSelectionError(ValueError):
    pass


def _normalize_backend(name: str) -> str:
    candidate = (name or "auto").strip().lower()
    if candidate not in _VALID_BACKENDS:
        raise BackendSelectionError(
            f"Unsupported backend '{name}'. Expected one of {sorted(_VALID_BACKENDS)}"
        )
    return candidate


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401

        return True
    except Exception:
        return False


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def detect_backend(preferred: str = "auto") -> BackendRuntime:
    """Resolve runtime backend from explicit value, env, and availability."""
    selected = _normalize_backend(preferred)
    if selected == "mlx":
        if not _mlx_available():
            raise BackendSelectionError("Requested backend 'mlx' but MLX is not installed.")
        return BackendRuntime(backend="mlx", source="argument")
    if selected == "cuda":
        if not _cuda_available():
            raise BackendSelectionError("Requested backend 'cuda' but CUDA runtime is unavailable.")
        return BackendRuntime(backend="cuda", source="argument")
    if selected == "cpu":
        return BackendRuntime(backend="cpu", source="argument")
    if selected != "auto":
        return BackendRuntime(backend=selected, source="argument")

    env_backend = os.environ.get("ANIMA_BACKEND", "auto")
    env_backend = _normalize_backend(env_backend)
    if env_backend == "mlx":
        if _mlx_available():
            return BackendRuntime(backend="mlx", source="ANIMA_BACKEND")
    elif env_backend == "cuda":
        if _cuda_available():
            return BackendRuntime(backend="cuda", source="ANIMA_BACKEND")
    elif env_backend == "cpu":
        return BackendRuntime(backend="cpu", source="ANIMA_BACKEND")

    if _mlx_available():
        return BackendRuntime(backend="mlx", source="auto-detect")

    if _cuda_available():
        return BackendRuntime(backend="cuda", source="auto-detect")

    return BackendRuntime(backend="cpu", source="auto-detect")


def get_backend(preferred: str = "auto") -> str:
    return detect_backend(preferred).backend


def get_torch_device(preferred: str = "auto"):
    import torch

    backend = get_backend(preferred)
    if backend == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")


def backend_report(preferred: str = "auto") -> dict[str, str]:
    runtime = detect_backend(preferred)
    return {
        "backend": runtime.backend,
        "selection_source": runtime.source,
    }
