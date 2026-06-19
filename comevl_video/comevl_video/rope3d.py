"""3D Rotary Position Embedding — upgrade of CoME-VL's 2D RoPE (paper §4.6).

CoME-VL fused image encoders with 2D RoPE (spatial only). For video we make
attention logits depend on the relative offset in (time, height, width), so a
token at the same spatial location but a different timestep is distinguished —
preserving motion information when aligning grids of different resolution.

Implementation: split each attention head's channels into three (near-)equal,
even-sized groups (one per axis) and apply standard rotary embedding within each
group using that axis' integer coordinate.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def _even_three_split(head_dim: int) -> Tuple[int, int, int]:
    """Split head_dim into three even parts that sum to head_dim."""
    base = head_dim // 3
    base -= base % 2  # make even
    d_t = d_y = base
    d_x = head_dim - d_t - d_y
    if d_x % 2 == 1:  # keep last group even, shift the parity to it
        d_x -= 1
        d_y += 1
    assert d_t % 2 == 0 and d_y % 2 == 0 and d_x % 2 == 0, (d_t, d_y, d_x)
    assert d_t + d_y + d_x == head_dim
    return d_t, d_y, d_x


def _rotate(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to one axis group.

    x:        [B, H, L, da]   (da even)
    pos:      [B, L]          integer coordinates on this axis
    inv_freq: [da // 2]
    """
    angles = pos.float()[..., None] * inv_freq          # [B, L, da/2]
    cos = angles.cos()[:, None]                         # [B, 1, L, da/2]
    sin = angles.sin()[:, None]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RoPE3D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.splits = _even_three_split(head_dim)
        for axis, da in zip(("t", "y", "x"), self.splits):
            inv_freq = 1.0 / (base ** (torch.arange(0, da, 2).float() / da))
            self.register_buffer(f"inv_freq_{axis}", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """x: [B, H, L, head_dim];  coords: [B, L, 3] integer (t, y, x)."""
        d_t, d_y, d_x = self.splits
        xt, xy, xx = torch.split(x, [d_t, d_y, d_x], dim=-1)
        xt = _rotate(xt, coords[..., 0], self.inv_freq_t)
        xy = _rotate(xy, coords[..., 1], self.inv_freq_y)
        xx = _rotate(xx, coords[..., 2], self.inv_freq_x)
        return torch.cat([xt, xy, xx], dim=-1)


def build_coords(t: int, h: int, w: int, batch: int, device=None) -> torch.Tensor:
    """Integer (t, y, x) coordinates for a t*h*w token grid -> [B, t*h*w, 3]."""
    ti = torch.arange(t, device=device).view(t, 1, 1).expand(t, h, w)
    yi = torch.arange(h, device=device).view(1, h, 1).expand(t, h, w)
    xi = torch.arange(w, device=device).view(1, 1, w).expand(t, h, w)
    coords = torch.stack([ti, yi, xi], dim=-1).reshape(t * h * w, 3)
    return coords[None].expand(batch, -1, -1)
