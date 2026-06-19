"""V-JEPA layerwise characterization (paper §4.1 note + §7 de-risking step 1).

The DINO layer-selection conclusion (L10-23) does NOT transfer to V-JEPA, which
is a spatio-temporal self-supervised encoder. This script re-derives a candidate
layer set for V-JEPA by:

  1. SPATIAL token entropy  per layer  — analogue of CoME-VL Fig.1 (low entropy =
     concentrated on salient regions -> good for grounding).
  2. TEMPORAL token entropy per layer  — marginalizes token energy onto the time
     axis (low entropy = motion concentrated in few steps).
  3. (optional) a linear PROBE per layer on a temporal task — the final decision
     signal; entropy only narrows the candidates.

Run offline on synthetic clips (random encoder) just to see the pipeline:

    python scripts/vjepa_layer_characterization.py --dummy
    python scripts/vjepa_layer_characterization.py            # real HF V-JEPA

Gate (from §7): if multi-layer doesn't beat a single layer, or V-JEPA doesn't win
on temporal tasks, drop the temporal expert.
"""
import argparse

import torch

from comevl_video.config import CoMEVLVideoConfig
from comevl_video.encoders import build_encoder


def _token_energy(z: torch.Tensor) -> torch.Tensor:
    """z: [B, t, n, d] -> per-token L2 energy [B, t, n]."""
    return z.norm(dim=-1)


def spatial_entropy(z: torch.Tensor) -> float:
    """Mean (over B,t) normalized Shannon entropy of energy over SPATIAL tokens."""
    e = _token_energy(z)                              # [B, t, n]
    p = e / e.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    h = -(p * (p.clamp_min(1e-9)).log()).sum(dim=-1)  # [B, t]
    return (h / torch.log(torch.tensor(float(z.shape[2])))).mean().item()


def temporal_entropy(z: torch.Tensor) -> float:
    """Mean (over B,n) normalized Shannon entropy of energy over TIME."""
    if z.shape[1] == 1:
        return 0.0
    e = _token_energy(z).transpose(1, 2)              # [B, n, t]
    p = e / e.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    h = -(p * (p.clamp_min(1e-9)).log()).sum(dim=-1)  # [B, n]
    return (h / torch.log(torch.tensor(float(z.shape[1])))).mean().item()


def suggest_band(entropies, k: int = 8):
    """Pick the contiguous band of `k` layers with the lowest mean spatial entropy."""
    n = len(entropies)
    k = min(k, n)
    best, best_lo = float("inf"), 0
    for lo in range(0, n - k + 1):
        m = sum(entropies[lo:lo + k]) / k
        if m < best:
            best, best_lo = m, lo
    return list(range(best_lo, best_lo + k)), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dummy", action="store_true", help="random encoder, offline")
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--band", type=int, default=8, help="candidate band width")
    args = ap.parse_args()

    cfg = CoMEVLVideoConfig(dummy=args.dummy)
    spec = cfg.spec("vjepa")
    enc = build_encoder(spec, cfg).eval()

    video = torch.randn(args.clips, args.frames, 3, args.size, args.size)
    with torch.no_grad():
        out = enc(video)

    print(f"V-JEPA: {spec.num_layers} layers, dim={spec.dim}, "
          f"t_e={out.t}, grid={out.h}x{out.w}\n")
    print(f"{'layer':>5} | {'spatial_H':>10} | {'temporal_H':>11}")
    print("-" * 34)
    sp = []
    for l, z in enumerate(out.layers):
        s, t = spatial_entropy(z), temporal_entropy(z)
        sp.append(s)
        print(f"{l:>5} | {s:>10.4f} | {t:>11.4f}")

    band, mean_h = suggest_band(sp, k=args.band)
    print(f"\nsuggested candidate layers (lowest spatial entropy, width {args.band}): "
          f"{band}  (mean H={mean_h:.4f})")
    print("NOTE: confirm with a per-layer linear probe on a temporal benchmark "
          "before locking this set (§7).")


if __name__ == "__main__":
    main()
