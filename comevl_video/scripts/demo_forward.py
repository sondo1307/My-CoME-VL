"""Smoke test: build CoME-VL-Video and run a forward (+ backward) pass.

Runs fully offline with random ("dummy") encoders so you can verify the wiring
before downloading any weights:

    python scripts/demo_forward.py            # tiny dummy config, CPU-friendly
    python scripts/demo_forward.py --real     # try real HF encoders + Qwen2 LLM
"""
import argparse
from dataclasses import replace

import torch

from comevl_video import CoMEVLVideo, CoMEVLVideoConfig


def tiny_dummy_config() -> CoMEVLVideoConfig:
    cfg = CoMEVLVideoConfig(dummy=True, d_model=256, n_heads=8,
                            target_t=4, compress_t=2, d_llm=512)
    # shrink encoder grids so the smoke test is fast on CPU
    cfg.encoders = [replace(e, grid=(8, 8)) for e in cfg.encoders]
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="use real HF encoders + LLM")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()

    cfg = CoMEVLVideoConfig(dummy=False) if args.real else tiny_dummy_config()
    model = CoMEVLVideo(cfg)
    model.train()

    B, T, C, H, W = 1, args.frames, 3, args.size, args.size
    video = torch.randn(B, T, C, H, W)

    print(f"== CoME-VL-Video forward ==")
    print(f"input video           : {tuple(video.shape)}")
    vis = model.encode_video(video)
    print(f"visual tokens (-> LLM): {tuple(vis.shape)}   (d_llm={cfg.d_llm})")
    print(f"fusion gates          : {model.fusion.gates}  (≈0 at init by design §4.7)")
    print(f"trainable params      : {model.num_trainable()/1e6:.2f}M "
          f"(encoders frozen §3)")

    # verify gradients flow into the trainable (non-encoder) modules
    loss = vis.float().pow(2).mean()
    loss.backward()
    g = sum(p.grad.abs().sum() for p in model.trainable_parameters() if p.grad is not None)
    print(f"backward OK           : sum|grad| over trainable = {g.item():.4f}")

    # per-encoder learned layer weights (entropy-guided set, soft-merged) §4.3
    for name, m in model.merge.items():
        w = m.weights
        print(f"  merge[{name:6s}] layers={list(m.layer_indices)[:3]}...  "
              f"weights[min/max]={w.min():.3f}/{w.max():.3f}")


if __name__ == "__main__":
    main()
