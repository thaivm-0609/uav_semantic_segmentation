"""Inference latency and frames-per-second measurement."""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional

import numpy as np


def _synchronize(device: Optional[object]) -> None:
    """Wait for queued CUDA work when ``device`` is a CUDA torch device.

    Args:
        device: A ``torch.device``, or ``None`` for CPU-only callables.
    """
    if device is None:
        return
    if getattr(device, "type", None) != "cuda":
        return
    import torch

    torch.cuda.synchronize(device)


def measure_latency(
    fn: Callable[[], None],
    warmup: int = 2,
    iterations: int = 10,
    device: Optional[object] = None,
) -> Dict[str, float]:
    """Time a callable and convert the mean duration into FPS.

    The measured function should include preprocessing that belongs to the
    method (superpixels for the SVM, normalization for the network) so the
    comparison reflects end-to-end cost per image.

    Args:
        fn: Zero-argument callable that runs one image inference.
        warmup: Unmeasured calls used to fill caches and allocate buffers.
        iterations: Number of timed calls.
        device: Torch device. CUDA calls are synchronized before the timer
            stops, otherwise GPU work would be under-reported.

    Returns:
        Dictionary with ``latency_ms``, ``latency_ms_std``, and ``fps``.
    """
    if iterations <= 0:
        raise ValueError("iterations must be positive.")
    for _ in range(max(warmup, 0)):
        fn()
    _synchronize(device)

    samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        _synchronize(device)
        start = time.perf_counter()
        fn()
        _synchronize(device)
        samples[index] = (time.perf_counter() - start) * 1000.0

    mean_ms = float(samples.mean())
    return {
        "latency_ms": mean_ms,
        "latency_ms_std": float(samples.std()),
        "fps": (1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }
