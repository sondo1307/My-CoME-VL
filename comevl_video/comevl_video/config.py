"""Configuration for CoME-VL-Video.

A single dataclass that fully describes the model. Defaults are set so the model
can run a forward pass *offline* with `dummy=True` (random encoders) — useful for
wiring/debugging before downloading real weights.

Maps to the architecture spec (comevl_video_architecture.md):
  - three frozen encoders (SigLIP2, DINOv3, V-JEPA2)         §3
  - per-encoder entropy-guided candidate layers              §4.1
  - common fusion hidden dim `d`                             §4.3
  - temporal alignment target `t`                            §4.5
  - token budget after temporal compression                 §4.8
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class EncoderSpec:
    """Describes one vision encoder and which of its layers we fuse."""
    name: str                      # logical name: "siglip" | "dino" | "vjepa"
    hf_model: str                  # HuggingFace id (used when dummy=False)
    num_layers: int                # number of transformer layers exposed as hidden_states
    dim: int                       # native hidden dim of this encoder
    grid: Tuple[int, int]          # (h, w) spatial token grid per frame/clip
    layer_indices: List[int]       # entropy-guided candidate layers to merge  §4.1
    time_factor: int = 1           # output temporal downsample (V-JEPA tubelet -> 2)  §4.5
    num_prefix_tokens: int = 0     # CLS / register tokens to drop


def default_encoders() -> List[EncoderSpec]:
    return [
        # SigLIP2: semantic, contrastive -> fusion QUERY; all layers (high entropy)
        EncoderSpec(
            name="siglip",
            hf_model="google/siglip2-so400m-patch16-naflex",
            num_layers=27, dim=1152, grid=(16, 16),
            layer_indices=list(range(0, 27)),          # all layers  §4.1
            time_factor=1, num_prefix_tokens=0,
        ),
        # DINOv3: spatial, self-supervised -> fusion KEY/VALUE; deep low-entropy layers
        EncoderSpec(
            name="dino",
            hf_model="facebook/dinov3-vitl16-pretrain-lvd1689m",
            num_layers=24, dim=1024, grid=(16, 16),
            layer_indices=list(range(10, 24)),         # L10-23 (low entropy)  §4.1
            time_factor=1, num_prefix_tokens=5,        # CLS + 4 register tokens
        ),
        # V-JEPA2: temporal, self-supervised -> fusion KEY/VALUE; NEW temporal expert
        # NOTE: layer_indices here are PROVISIONAL. They must be re-derived with
        # scripts/vjepa_layer_characterization.py (temporal entropy + per-layer probe).
        EncoderSpec(
            name="vjepa",
            hf_model="facebook/vjepa2-vitl-fpc64-256",
            num_layers=24, dim=1024, grid=(16, 16),
            layer_indices=list(range(12, 24)),         # PROVISIONAL  §4.1 note
            time_factor=2, num_prefix_tokens=0,        # tubelet halves time  §4.5
        ),
    ]


@dataclass
class CoMEVLVideoConfig:
    # --- encoders ---
    encoders: List[EncoderSpec] = field(default_factory=default_encoders)
    freeze_encoders: bool = True                       # all three frozen  §3

    # --- fusion ---
    d_model: int = 1024                                # shared hidden dim `d`  §4.3
    n_heads: int = 8
    rope_base: float = 10000.0
    fusion_dropout: float = 0.0
    gate_init: float = 0.0                             # tanh(gamma)=0 at init  §4.7

    # --- temporal ---
    target_t: int = 8                                  # common timesteps after align  §4.5
    compress_t: int = 4                                # timesteps kept after compression  §4.8

    # --- LLM ---
    llm_model: str = "Qwen/Qwen2-1.5B"                 # decoder backbone  §6
    d_llm: int = 1536                                  # Qwen2-1.5B hidden size

    # --- runtime ---
    dummy: bool = False                                # True -> random encoders + dummy LLM (offline)

    @property
    def query_encoder(self) -> str:
        return self.encoders[0].name                   # SigLIP is the residual/query trunk

    def spec(self, name: str) -> EncoderSpec:
        for e in self.encoders:
            if e.name == name:
                return e
        raise KeyError(f"no encoder named {name!r}")
