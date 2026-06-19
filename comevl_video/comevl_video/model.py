"""CoME-VL-Video — full model wiring (paper §2 overview, glue for §4.1–§4.8).

Data flow (matches comevl_video_architecture.svg):

  video [B,T,C,H,W]
    -> 3 frozen encoders (SigLIP2, DINOv3, V-JEPA2)              §3
    -> per-encoder multi-layer merge (entropy layers + OL + soft weights)  §4.1-4.3
    -> temporal alignment to a common t                          §4.5
    -> flatten to (t,y,x) token grids + 3D-RoPE gated fusion     §4.6-4.7
    -> temporal token compression (fixed budget)                 §4.8
    -> projector -> LLM (Qwen2)                                  §6
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import CoMEVLVideoConfig
from .encoders import TemporalAlign, build_encoder
from .fusion import GatedTriFusion
from .layer_merge import LayerMerge
from .rope3d import build_coords
from .temporal_compress import TemporalCompress


class CoMEVLVideo(nn.Module):
    def __init__(self, config: CoMEVLVideoConfig):
        super().__init__()
        self.config = config
        d = config.d_model

        # --- frozen encoders + per-encoder multi-layer merge ---
        self.encoders = nn.ModuleDict()
        self.merge = nn.ModuleDict()
        for spec in config.encoders:
            self.encoders[spec.name] = build_encoder(spec, config)
            self.merge[spec.name] = LayerMerge(spec.dim, spec.layer_indices, d_out=d)

        # --- temporal alignment + fusion + compression ---
        self.align = TemporalAlign(config.target_t)
        self.fusion = GatedTriFusion(
            d, config.n_heads, base=config.rope_base,
            dropout=config.fusion_dropout, gate_init=config.gate_init,
        )
        self.compress = TemporalCompress(config.compress_t, d_model=d)

        # --- projector to LLM space ---
        self.projector = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.d_llm))

        # --- LLM backbone ---
        self.llm = None
        if not config.dummy:
            try:
                from transformers import AutoModelForCausalLM
                self.llm = AutoModelForCausalLM.from_pretrained(config.llm_model)
            except Exception as e:
                warnings.warn(f"[comevl_video] could not load LLM {config.llm_model!r} ({e}); "
                              f"encode_video still works, forward()/generate() disabled.")

    # ------------------------------------------------------------------ #
    def _encode_one(self, name: str, video: torch.Tensor):
        """Run encoder `name` -> merged, time-aligned tokens + coords."""
        out = self.encoders[name](video)                  # EncoderOutput
        v = self.merge[name](out.layers)                  # [B, t_e, n, d]   §4.1-4.3
        v = self.align(v, out.t)                           # [B, t, n, d]     §4.5
        B, t, n, d = v.shape
        tokens = v.reshape(B, t * n, d)
        coords = build_coords(t, out.h, out.w, B, device=v.device)  # [B, t*n, 3]
        return tokens, coords, (t, n)

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """video [B,T,C,H,W] -> visual tokens [B, N, d_llm] for the LLM."""
        sig, sig_c, (t, n_sig) = self._encode_one("siglip", video)
        din, din_c, _ = self._encode_one("dino", video)
        vje, vje_c, _ = self._encode_one("vjepa", video)

        fused = self.fusion(sig, sig_c, din, din_c, vje, vje_c)  # [B, t*n_sig, d]  §4.6-4.7
        fused = self.compress(fused, t=t, n_spatial=n_sig)       # [B, t'*n_sig, d] §4.8
        return self.projector(fused)                             # [B, N, d_llm]

    # ------------------------------------------------------------------ #
    def forward(self, video: torch.Tensor, input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None):
        """Prepend visual tokens to the text stream and run the LLM.

        Returns the HF CausalLM output (logits / loss) when an LLM is loaded,
        otherwise just the visual tokens (useful in dummy/offline mode).
        """
        vis = self.encode_video(video)                            # [B, Nv, d_llm]
        if self.llm is None:
            return {"visual_tokens": vis, "gates": self.fusion.gates}

        if input_ids is None:
            raise ValueError("input_ids is required when an LLM is loaded")
        embed = self.llm.get_input_embeddings()
        tok_emb = embed(input_ids)                                # [B, Lt, d_llm]
        inputs_embeds = torch.cat([vis, tok_emb], dim=1)

        B, Nv, _ = vis.shape
        vis_mask = torch.ones(B, Nv, dtype=torch.long, device=vis.device)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        full_mask = torch.cat([vis_mask, attention_mask], dim=1)

        full_labels = None
        if labels is not None:
            ignore = torch.full((B, Nv), -100, dtype=labels.dtype, device=labels.device)
            full_labels = torch.cat([ignore, labels], dim=1)

        return self.llm(inputs_embeds=inputs_embeds, attention_mask=full_mask,
                        labels=full_labels)

    # ------------------------------------------------------------------ #
    def trainable_parameters(self):
        """Everything except the frozen encoders (and frozen LLM if you freeze it)."""
        for n, p in self.named_parameters():
            if p.requires_grad and not n.startswith("encoders."):
                yield p

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())
