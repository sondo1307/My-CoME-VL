"""Orthogonal Layer (OL) — inherited from CoME-VL (paper §4.2 / §A.1).

A lightweight (semi-)orthogonal linear projection applied per selected layer
before mixing. Being (semi-)orthogonal it acts as a near-isometry (no degenerate
scaling) and pushes each layer's contribution into complementary subspaces,
reducing redundancy between adjacent layers.

    z_i = Q_i h_i ,   Q_i^T Q_i = I

In the original CoME-VL this is implemented with
`torch.nn.utils.parametrizations.orthogonal`, which keeps the weight on the
Stiefel manifold during training. We replicate that, with an orthogonal-init
fallback when the parametrization is unavailable.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:  # hard constraint: weight stays (semi-)orthogonal during training
    from torch.nn.utils.parametrizations import orthogonal as _orthogonal_param
    _HAS_ORTH = True
except Exception:  # pragma: no cover
    _HAS_ORTH = False


class OrthogonalLinear(nn.Module):
    """Linear layer whose weight matrix is constrained (semi-)orthogonal."""

    def __init__(self, d_in: int, d_out: int | None = None, bias: bool = False):
        super().__init__()
        d_out = d_out or d_in
        fc = nn.Linear(d_in, d_out, bias=bias)
        if _HAS_ORTH:
            self.fc = _orthogonal_param(fc)
        else:  # fallback: orthogonal init only (not maintained during training)
            nn.init.orthogonal_(fc.weight)
            self.fc = fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)
