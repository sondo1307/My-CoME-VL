"""Frozen vision encoders + temporal alignment (paper §3, §4.4, §4.5).

Three complementary encoders, all frozen:
  - SigLIP2  (semantic)   — image encoder, runs per frame
  - DINOv3   (spatial)    — image encoder, runs per frame
  - V-JEPA2  (temporal)   — video encoder, NEW; tubelet halves the time axis

Each encoder exposes its per-layer hidden states reshaped to a common layout:
    [B, t_e, n_e, d_e]   for every selected layer
plus its spatial grid (h, w) and output timesteps t_e.

`build_encoder` returns a real HuggingFace-backed wrapper, or a DummyEncoder
(random, content-dependent, no grad) when `config.dummy=True` or the HF model
cannot be loaded — so the whole pipeline runs offline.

TemporalAlign resamples every encoder's t_e to a common `t` (§4.5). The paper's
preferred mechanism is choosing the *input* frame count per encoder so t_e==t
with no parameters; `frames_for_target_t` gives that mapping. Here we additionally
resample on the output side to stay robust to arbitrary factors.
"""
from __future__ import annotations

import warnings
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CoMEVLVideoConfig, EncoderSpec


class EncoderOutput:
    """Container: per-layer features [B, t_e, n_e, d_e] + grid metadata."""

    def __init__(self, layers: List[torch.Tensor], t: int, grid, dim: int):
        self.layers = layers
        self.t = t
        self.h, self.w = grid
        self.dim = dim

    @property
    def n(self) -> int:
        return self.h * self.w


class DummyEncoder(nn.Module):
    """Content-dependent random encoder (frozen) for offline wiring/tests."""

    def __init__(self, spec: EncoderSpec):
        super().__init__()
        self.spec = spec
        # fixed random patch projection (buffer => not trained, but content-aware)
        self.register_buffer("proj", torch.randn(3, spec.dim) / (3 ** 0.5))
        self.register_buffer(
            "layer_bias", torch.randn(spec.num_layers, spec.dim) * 0.02
        )

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> EncoderOutput:
        # video: [B, T, C, H, W]
        B, T, C, H, W = video.shape
        h, w = self.spec.grid
        t_e = max(1, T // self.spec.time_factor)
        # pool frames to the grid, optionally merge time by the tubelet factor
        frames = video.reshape(B * T, C, H, W)
        patches = F.adaptive_avg_pool2d(frames, (h, w))          # [B*T, C, h, w]
        patches = patches.reshape(B, T, C, h * w).permute(0, 1, 3, 2)  # [B,T,n,C]
        if self.spec.time_factor > 1:
            keep = t_e * self.spec.time_factor
            patches = patches[:, :keep].reshape(B, t_e, self.spec.time_factor, h * w, C).mean(2)
        else:
            patches = patches[:, :t_e]
        base = patches @ self.proj                               # [B, t_e, n, dim]
        layers = [base + self.layer_bias[l] for l in range(self.spec.num_layers)]
        return EncoderOutput(layers, t=t_e, grid=(h, w), dim=self.spec.dim)


class HFVisionEncoder(nn.Module):
    """Wraps a HuggingFace vision/video model exposing output_hidden_states."""

    def __init__(self, spec: EncoderSpec, freeze: bool = True):
        super().__init__()
        from transformers import AutoModel  # local import: optional dependency
        self.spec = spec
        self.model = AutoModel.from_pretrained(spec.hf_model)
        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.model.eval()

    def forward(self, video: torch.Tensor) -> EncoderOutput:
        B, T, C, H, W = video.shape
        h, w = self.spec.grid
        p = self.spec.num_prefix_tokens
        if self.spec.name == "vjepa":
            # video model: feed the clip directly; it returns spatio-temporal tokens.
            out = self.model(video.transpose(1, 2), output_hidden_states=True)  # [B,C,T,H,W]
            hs = out.hidden_states  # tuple, each [B, t_e*h*w (+p), dim]
            t_e = max(1, T // self.spec.time_factor)
            layers = [s[:, p:].reshape(B, t_e, h * w, self.spec.dim) for s in hs[1:]]
        else:
            # image model: fold frames into batch, run per frame
            frames = video.reshape(B * T, C, H, W)
            out = self.model(pixel_values=frames, output_hidden_states=True)
            hs = out.hidden_states  # tuple, each [B*T, p + h*w, dim]
            layers = [s[:, p:].reshape(B, T, h * w, self.spec.dim) for s in hs[1:]]
            t_e = T
        return EncoderOutput(layers, t=t_e, grid=(h, w), dim=self.spec.dim)


def build_encoder(spec: EncoderSpec, config: CoMEVLVideoConfig) -> nn.Module:
    if config.dummy:
        return DummyEncoder(spec)
    try:
        return HFVisionEncoder(spec, freeze=config.freeze_encoders)
    except Exception as e:  # offline / model unavailable -> graceful fallback
        warnings.warn(
            f"[comevl_video] could not load HF encoder {spec.hf_model!r} ({e}); "
            f"falling back to DummyEncoder for {spec.name!r}."
        )
        return DummyEncoder(spec)


def frames_for_target_t(spec: EncoderSpec, target_t: int) -> int:
    """How many input frames to feed `spec` so its output has `target_t` steps (§4.5)."""
    return target_t * spec.time_factor


class TemporalAlign(nn.Module):
    """Resample each encoder's time axis to a common `target_t` (§4.5)."""

    def __init__(self, target_t: int):
        super().__init__()
        self.target_t = target_t

    def forward(self, feat: torch.Tensor, t_e: int) -> torch.Tensor:
        """feat: [B, t_e, n, d] -> [B, target_t, n, d]."""
        if t_e == self.target_t:
            return feat
        B, _, n, d = feat.shape
        x = feat.permute(0, 2, 3, 1).reshape(B * n, d, t_e)       # [B*n, d, t_e]
        x = F.interpolate(x, size=self.target_t, mode="linear", align_corners=False)
        return x.reshape(B, n, d, self.target_t).permute(0, 3, 1, 2)
