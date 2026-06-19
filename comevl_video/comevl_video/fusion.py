"""Three-stream, two-gate fusion with 3D-RoPE cross-attention (paper §4.6 + §4.7).

CoME-VL fused two encoders with a single gate. Here SigLIP is the semantic trunk
(query + residual) and there are two independently-gated cross-attention branches:

    V_fused = V_SigLIP
            + tanh(gamma_d) · CrossAttn3D(Q=V_SigLIP, KV=V_DINO)    # spatial / grounding
            + tanh(gamma_t) · CrossAttn3D(Q=V_SigLIP, KV=V_VJEPA)   # temporal / motion

Gates init at 0 (tanh(0)=0) so the model starts as plain SigLIP and opens the
branches gradually during training — the de-risking schedule in §7.

Token count of the output equals the SigLIP (query) token count, so fusion never
inflates the LLM context — the key efficiency property inherited from CoME-VL.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope3d import RoPE3D


class CrossAttention3DRoPE(nn.Module):
    """Single cross-attention head-set: SigLIP queries attend to encoder-e KV."""

    def __init__(self, d_model: int, n_heads: int, base: float = 10000.0, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RoPE3D(self.head_dim, base=base)
        self.dropout = dropout

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # [B,H,L,d]

    def forward(self, q_feat, q_coords, kv_feat, kv_coords) -> torch.Tensor:
        # q_feat: [B,Nq,d]  kv_feat: [B,Nk,d]  coords: [B,N,3]
        q = self._heads(self.q_proj(self.ln_q(q_feat)))
        kv = self.ln_kv(kv_feat)
        k = self._heads(self.k_proj(kv))
        v = self._heads(self.v_proj(kv))

        q = self.rope(q, q_coords)          # 3D-RoPE on query
        k = self.rope(k, kv_coords)         # 3D-RoPE on key

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        if self.dropout:
            attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, v)                              # [B,H,Nq,d]
        B, H, Nq, dh = out.shape
        out = out.transpose(1, 2).reshape(B, Nq, H * dh)
        return self.o_proj(out)


class GatedTriFusion(nn.Module):
    """SigLIP trunk + two gated cross-attention branches (DINO, V-JEPA)."""

    def __init__(self, d_model: int, n_heads: int, base: float = 10000.0,
                 dropout: float = 0.0, gate_init: float = 0.0):
        super().__init__()
        self.attn_dino = CrossAttention3DRoPE(d_model, n_heads, base, dropout)
        self.attn_vjepa = CrossAttention3DRoPE(d_model, n_heads, base, dropout)
        self.gamma_d = nn.Parameter(torch.full((1,), float(gate_init)))
        self.gamma_t = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, sig, sig_coords, dino, dino_coords, vjepa, vjepa_coords) -> torch.Tensor:
        out = sig
        out = out + torch.tanh(self.gamma_d) * self.attn_dino(sig, sig_coords, dino, dino_coords)
        out = out + torch.tanh(self.gamma_t) * self.attn_vjepa(sig, sig_coords, vjepa, vjepa_coords)
        return out

    @property
    def gates(self) -> dict:
        return {
            "dino": float(torch.tanh(self.gamma_d).item()),
            "vjepa": float(torch.tanh(self.gamma_t).item()),
        }
