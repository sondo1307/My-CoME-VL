# CoME-VL-Video

A clean reimplementation of the **CoME-VL** ideas extended to **video**, built on
**HuggingFace `transformers`** — **no dependency on Molmo/OLMo**.

Three frozen, complementary vision encoders feed a redundancy-aware multi-layer
merge and a 3D-RoPE gated cross-attention fusion, then a temporal token
compressor keeps the LLM context bounded:

```
video [B,T,C,H,W]
  → SigLIP2 (semantic) | DINOv3 (spatial) | V-JEPA2 (temporal)   [frozen]
  → per-encoder: entropy layers → Orthogonal Layer → soft-weighted merge
  → temporal alignment (common t)
  → 3D-RoPE cross-attention, two gates (SigLIP=Q ; DINO,V-JEPA=K/V)
  → temporal token compression (fixed budget)
  → projector → Qwen2 LLM → text / grounding tokens
```

## Quick start (offline, no weights needed)

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/demo_forward.py                 # forward + backward smoke test
PYTHONPATH=. python scripts/vjepa_layer_characterization.py --dummy
```

`--dummy`/default-tiny mode uses random encoders so the whole pipeline runs on CPU
without downloading anything. Add `--real` / drop `--dummy` to use real HF weights.

## Module map (→ spec in `comevl_video_architecture.md`)

| Spec § | Component | File | Status |
|---|---|---|---|
| §3, §4.4 | 3 frozen encoders + temporal align | `comevl_video/encoders.py` | DINO/SigLIP inherited, **V-JEPA new** |
| §4.1 | entropy-guided candidate layers | `config.py` (`layer_indices`) + char. script | inherited |
| §4.2 | Orthogonal Layer (OL) | `orthogonal_layer.py` | inherited |
| §4.3 | soft-weighted multi-layer merge | `layer_merge.py` | inherited |
| §4.5 | temporal alignment | `encoders.py` (`TemporalAlign`) | **new (MERV-style)** |
| §4.6 | 3D-RoPE | `rope3d.py` | **upgrade (2D→3D)** |
| §4.7 | two-gate tri-stream fusion | `fusion.py` (`GatedTriFusion`) | **upgrade (2→3 streams)** |
| §4.8 | temporal token compression | `temporal_compress.py` | **new** |
| §6 | LLM head (Qwen2) | `model.py` (`CoMEVLVideo`) | swapped (no Molmo) |
| §7 | V-JEPA layer de-risking | `scripts/vjepa_layer_characterization.py` | **new** |

## What this maps to in the original CoME-VL code

| Original (`olmo/`) | Here |
|---|---|
| `TwoStageWeightedLLNSum`, `LLN`, `_orthogonal_param` (`model.py`) | `orthogonal_layer.py` + `layer_merge.py` |
| `idx1/idx2`, `alpha_logits/beta_logits` (`model.py`) | `EncoderSpec.layer_indices` + `LayerMerge.alpha` |
| `cross_rope.py` (2D, 2 encoders) | `rope3d.py` + `fusion.py` (3D, 3 encoders, 2 gates) |
| `image_vit.py` dual encoder | `encoders.py` triple encoder |
| `class Molmo` glue | `CoMEVLVideo` |

## Design notes / honesty

- **Encoders frozen** (§3). Only merge, fusion, compression, projector (and
  optionally the LLM) train. `model.num_trainable()` ≈ 1.5M in the tiny config.
- **Gates start at 0** (`tanh(0)=0`, §4.7) so training begins as plain SigLIP and
  opens the DINO/V-JEPA branches gradually — the de-risking schedule of §7.
- **V-JEPA layer set is provisional** in `config.py`. Re-derive it with
  `vjepa_layer_characterization.py` (entropy narrows candidates; a per-layer probe
  on a temporal benchmark makes the final call — §7).
- **Real-weight integration is best-effort.** HF model ids in `config.py` and the
  forward signatures in `encoders.py::HFVisionEncoder` (esp. V-JEPA's hidden-state
  layout and grid) should be verified against the exact `transformers` version you
  install; `build_encoder` falls back to a dummy encoder with a warning if a model
  can't be loaded, so wiring stays testable.
- **Training loop is not included** — the model exposes a standard HF-style
  `forward(video, input_ids, attention_mask, labels)` returning loss/logits, so you
  can drop it into a `Trainer` or a plain PyTorch loop.

## Suggested next steps

1. Verify each HF encoder loads and check `hidden_states` shapes/grids (`--real`).
2. Run `vjepa_layer_characterization.py` on real clips → lock V-JEPA layer band.
3. Reproduce the 2-encoder image baseline (SigLIP+DINO) first, then add V-JEPA with
   `gate_init=0` and confirm no regression before opening the temporal gate.
