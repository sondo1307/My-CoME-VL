"""Multi-level feature merging — inherited from CoME-VL (paper §4.1 + §4.2 + §4.3).

For one encoder e, given its per-layer hidden states, we:
  1. select an entropy-guided candidate set of layers  L_e         (§4.1)
  2. LayerNorm + Orthogonal-Layer project each selected layer       (§4.2)
  3. take a softmax-weighted sum with learnable per-layer weights   (§4.3)

        V_e = sum_{l in L_e}  w_l^(e) · OL_e( LN( Z^(l)_e ) ) ,
        w^(e) = softmax(alpha^(e))

This mirrors `TwoStageWeightedLLNSum` + `pool1/pool2` + `alpha_logits/beta_logits`
in the original `olmo/model.py`, but as a clean standalone module.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn

from .orthogonal_layer import OrthogonalLinear


class LayerMerge(nn.Module):
    def __init__(self, d_in: int, layer_indices: Sequence[int], d_out: int | None = None):
        super().__init__()
        self.layer_indices = list(layer_indices)
        d_out = d_out or d_in
        self.ln = nn.LayerNorm(d_in)
        self.ol = OrthogonalLinear(d_in, d_out)
        # learnable soft-aggregation weights (one scalar per selected layer)
        self.alpha = nn.Parameter(torch.zeros(len(self.layer_indices)))

    def forward(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """hidden_states: list of per-layer tensors, each [..., d_in].

        Returns the merged representation V_e with shape [..., d_out].
        """
        w = self.alpha.softmax(dim=0)
        out = None
        for k, idx in enumerate(self.layer_indices):
            term = w[k] * self.ol(self.ln(hidden_states[idx]))
            out = term if out is None else out + term
        return out

    @property
    def weights(self) -> torch.Tensor:
        """Current (softmax-normalised) per-layer weights — handy for inspection."""
        return self.alpha.detach().softmax(dim=0)
