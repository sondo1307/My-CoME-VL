"""CoME-VL-Video: multi-encoder (SigLIP2 + DINOv3 + V-JEPA2) video VLM.

A clean, HuggingFace-based reimplementation of the CoME-VL ideas (Orthogonal
Layer, entropy-guided multi-layer merge, RoPE cross-attention fusion) extended to
video — with no dependency on the Molmo/OLMo codebase.
"""
from .config import CoMEVLVideoConfig, EncoderSpec, default_encoders
from .model import CoMEVLVideo
from .orthogonal_layer import OrthogonalLinear
from .layer_merge import LayerMerge
from .rope3d import RoPE3D, build_coords
from .fusion import CrossAttention3DRoPE, GatedTriFusion
from .temporal_compress import TemporalCompress

__all__ = [
    "CoMEVLVideoConfig", "EncoderSpec", "default_encoders",
    "CoMEVLVideo",
    "OrthogonalLinear", "LayerMerge",
    "RoPE3D", "build_coords",
    "CrossAttention3DRoPE", "GatedTriFusion",
    "TemporalCompress",
]
