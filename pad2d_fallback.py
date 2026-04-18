"""
Pure-PyTorch fallback for the custom pad2d / pad2dT CUDA operators.

Implements symmetric, reflect, and replicate 2-D padding with exact
adjoint (transpose) so that  <pad2d(x), y> == <x, pad2dT(y)>.
"""
import torch
from typing import List

__all__ = ["pad2d", "pad2dT", "Pad2d", "Pad2dT"]


def _index_map_1d(size: int, pad_lo: int, pad_hi: int, mode: str) -> torch.Tensor:
    """Build an index vector of length (pad_lo + size + pad_hi) that maps each
    position in the padded tensor back to an index in [0, size)."""
    if mode == "symmetric":
        left = torch.arange(pad_lo - 1, -1, -1)
        right = torch.arange(size - 1, size - 1 - pad_hi, -1)
    elif mode == "reflect":
        left = torch.arange(pad_lo, 0, -1)
        right = torch.arange(size - 2, size - 2 - pad_hi, -1)
    elif mode == "replicate":
        left = torch.zeros(pad_lo, dtype=torch.long)
        right = torch.full((pad_hi,), size - 1, dtype=torch.long)
    else:
        raise ValueError(f"Unknown padding mode '{mode}'")

    interior = torch.arange(0, size)
    return torch.cat([left.long(), interior.long(), right.long()])


# ── forward ──────────────────────────────────────────────────────────

def pad2d(data: torch.Tensor, padding: List[int], mode: str) -> torch.Tensor:
    """Pad a [N,C,H,W] tensor. *padding* = [left, right, top, bottom]."""
    mode = _normalise_mode(mode)
    pl, pr, pt, pb = padding
    _, _, H, W = data.shape

    w_idx = _index_map_1d(W, pl, pr, mode).to(data.device)
    h_idx = _index_map_1d(H, pt, pb, mode).to(data.device)

    return data[:, :, h_idx][:, :, :, w_idx]


# ── transpose (adjoint) ─────────────────────────────────────────────

def pad2dT(data_padded: torch.Tensor, padding: List[int], mode: str) -> torch.Tensor:
    """Adjoint of pad2d:  <pad2d(x), y> == <x, pad2dT(y)>."""
    mode = _normalise_mode(mode)
    pl, pr, pt, pb = padding
    _, _, Hp, Wp = data_padded.shape
    H = Hp - pt - pb
    W = Wp - pl - pr

    w_idx = _index_map_1d(W, pl, pr, mode).to(data_padded.device)
    h_idx = _index_map_1d(H, pt, pb, mode).to(data_padded.device)

    N, C, _, _ = data_padded.shape

    # scatter-add along width, then along height
    tmp = torch.zeros(N, C, Hp, W, device=data_padded.device, dtype=data_padded.dtype)
    w_expand = w_idx[None, None, None, :].expand_as(data_padded)
    tmp.scatter_add_(3, w_expand, data_padded)

    out = torch.zeros(N, C, H, W, device=data_padded.device, dtype=data_padded.dtype)
    h_expand = h_idx[None, None, :, None].expand_as(tmp)
    out.scatter_add_(2, h_expand, tmp)

    return out


# ── nn.Module wrappers ───────────────────────────────────────────────

class Pad2d(torch.nn.Module):
    def __init__(self, padding: List[int] = [1, 1, 1, 1], mode: str = "symmetric"):
        super().__init__()
        self.padding: List[int] = padding
        self.mode: str = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pad2d(x, self.padding, self.mode)

    def extra_repr(self) -> str:
        return f"padding={self.padding}, mode='{self.mode}'"


class Pad2dT(torch.nn.Module):
    def __init__(self, padding: List[int] = [1, 1, 1, 1], mode: str = "symmetric"):
        super().__init__()
        self.padding: List[int] = padding
        self.mode: str = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pad2dT(x, self.padding, self.mode)

    def extra_repr(self) -> str:
        return f"padding={self.padding}, mode='{self.mode}'"


# ── helpers ──────────────────────────────────────────────────────────

def _normalise_mode(mode: str) -> str:
    if mode == "border":
        return "replicate"
    if mode == "reflection":
        return "reflect"
    return mode
