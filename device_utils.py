"""
Device utility for cross-platform support (CUDA / Apple Silicon MPS / CPU).
Provides automatic device detection and a portable autocast context manager.
"""
import torch
import sys


def get_best_device() -> str:
    """Return the best available PyTorch device string."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_device_count() -> int:
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return 1
    return 0


class portable_autocast:
    """Autocast wrapper that silently falls back to a no-op on MPS / CPU."""

    def __init__(self, enabled: bool = True, device_type: str | None = None):
        self._enabled = enabled
        if device_type is None:
            device_type = "cuda" if torch.cuda.is_available() else "cpu"
        self._device_type = device_type
        self._ctx = None

    def __enter__(self):
        if self._enabled and self._device_type == "cuda":
            self._ctx = torch.cuda.amp.autocast(True)
            self._ctx.__enter__()
        return self

    def __exit__(self, *args):
        if self._ctx is not None:
            self._ctx.__exit__(*args)
