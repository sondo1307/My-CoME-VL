"""Temporal token compression (paper §4.8) — NEW for video.

Video multiplies the token count by `t`. After fusion we pool the time axis down
to a fixed number of timesteps so the number of visual tokens handed to the LLM
stays bounded — preserving CoME-VL's "no context blow-up" property.

Default is parameter-free adaptive average pooling over time. A learned
query-attention pooler is provided as an alternative.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalCompress(nn.Module):
    def __init__(self, compress_t: int, d_model: int | None = None, mode: str = "avgpool"):
        super().__init__()
        self.compress_t = compress_t
        self.mode = mode
        if mode == "attn":
            assert d_model is not None
            self.query = nn.Parameter(torch.randn(compress_t, d_model) * 0.02)
            self.attn = nn.MultiheadAttention(d_model, num_heads=8, batch_first=True)

    def forward(self, x: torch.Tensor, t: int, n_spatial: int) -> torch.Tensor:
        """x: [B, t * n_spatial, d]  ->  [B, compress_t * n_spatial, d]."""
        B, L, d = x.shape
        assert L == t * n_spatial, f"{L} != {t}*{n_spatial}"
        x = x.view(B, t, n_spatial, d)

        if self.mode == "avgpool":
            # pool over the time axis, independently per spatial location
            xp = x.permute(0, 2, 3, 1).reshape(B * n_spatial, d, t)   # [B*n, d, t]
            xp = F.adaptive_avg_pool1d(xp, self.compress_t)            # [B*n, d, t']
            xp = xp.reshape(B, n_spatial, d, self.compress_t).permute(0, 3, 1, 2)
            out = xp.reshape(B, self.compress_t * n_spatial, d)
        elif self.mode == "attn":
            # learned query tokens attend over time, per spatial location
            xs = x.permute(0, 2, 1, 3).reshape(B * n_spatial, t, d)   # [B*n, t, d]
            q = self.query[None].expand(B * n_spatial, -1, -1)        # [B*n, t', d]
            pooled, _ = self.attn(q, xs, xs)                          # [B*n, t', d]
            out = pooled.reshape(B, n_spatial, self.compress_t, d) \
                        .permute(0, 2, 1, 3).reshape(B, self.compress_t * n_spatial, d)
        else:
            raise ValueError(self.mode)
        return out
