# GPU Training Guide — CoME-VL-Video

## Memory footprint estimate

### Model weights (frozen encoders + trainable)
```
SigLIP2 (SO400M)      ~ 400M params (frozen)
DINOv3 ViT-L          ~ 300M params (frozen)
V-JEPA2 ViT-L         ~ 300M params (frozen)
───────────────────────────────────
Frozen subtotal       ~ 1000M params
```

Trainable (merge + fusion + compress + LLM):
```
Per-encoder merge     3 × (LN + OL + 24 weights) ~ 4M params total
Fusion (3D-RoPE + gated attn × 2)              ~ 2M params
TemporalCompress                                ~ 2M params
Qwen2-1.5B (full LLM)                          ~ 1500M params
───────────────────────────────────
Trainable subtotal    ~ 1508M params
```

### Per-example memory (forward + backward, B=1, T=8, H=W=384)

| Stage | Size | Notes |
|---|---|---|
| Video input | ~100 MB | 1 × 8 × 3 × 384 × 384 × fp32 |
| Encoder outputs | ~800 MB | 3 encoders × multi-layer hidden states |
| Fused tokens (unfused) | ~50 MB | 16 × 16 × 8 × 1024 (before compress) |
| After compress | ~10 MB | 8 × 16 × 8 × 1024 (temporal pooled) |
| Fused + LLM embed | ~20 MB | ~2K token context |
| LLM hidden states (8 layers in typical backprop) | ~200 MB | per-layer activation cache |
| Gradients | ~6 GB | full model + optimizer state (if Adam) |
| **Total per batch** | **~7–8 GB** | order of magnitude |

## GPU recommendations

### Option A: Consumer / small lab setup
**RTX 4090 (24 GB) or A100 (40 GB)**

```
Config:
  - Batch size:          1–2 per GPU
  - Frames per clip:     8
  - Temporal compress:   4 (reduce from 8 → 4 timesteps kept)
  - Mixed precision:     BF16 or FP16 (saves ~50% memory)
  - Gradient checkpointing:  YES (trade compute for memory, ~30% overhead)
  
Est. VRAM: 12–16 GB (with BF16 + checkpointing)
→ fits in RTX 4090 comfortably
→ A100-40GB: batch 2–4, multiple GPUs not needed yet
```

**Training script template:**
```python
from torch.cuda.amp import autocast
from torch.nn.utils.checkpoint import checkpoint

model = CoMEVLVideo(cfg)
optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-4)

for batch in dataloader:
    with autocast(dtype=torch.bfloat16):  # automatic mixed precision
        # checkpoint: recompute activations during backward
        output = checkpoint(model.forward, batch['video'], batch['input_ids'], 
                           use_reentrant=False)
        loss = output.loss
    loss.backward()
    optimizer.step()
```

### Option B: Medium scale (multiple GPUs)
**2× RTX 4090 or 2–4× A100-40GB**

```
Config:
  - Batch size:          4–8 (distributed)
  - Frames:              8–16
  - Mixed precision:     BF16
  - Gradient checkpointing:  YES
  - FSDP or DDP:         YES (fully-sharded or data-parallel)
  
Est. per-GPU: 16–20 GB (scales well with DDP)
→ can do longer videos or larger batches
→ ~2× faster than single GPU (with DDP overhead)
```

**Use HF `Trainer` with `accelerate`:**
```bash
accelerate launch --multi_gpu --num_processes 2 \
  train.py --batch_size 4 --num_frames 16
```

### Option C: Budget / edge (single smaller GPU)
**RTX 4070 (12 GB) or A30 (24 GB)**

```
Config:
  - Batch size:          1 (mini-batch accumulation ✓)
  - Frames:              4–6
  - Mixed precision:     FP16 (aggressive)
  - Gradient checkpointing:  AGGRESSIVE (checkpoint every 2 blocks in LLM)
  - Quantization:        optional 8-bit (bnb.optim.Adam8bit)
  
Est. VRAM: 10–12 GB
→ slower wall-clock time, but training still viable
→ gradient accumulation steps=2–4 to simulate bigger batch
```

## Optimization checklist

### Memory savers (in order of impact)
1. **Mixed precision (BF16)** — 50% memory, ~5% speed trade-off
   ```python
   autocast(dtype=torch.bfloat16)
   ```
2. **Gradient checkpointing** — 30% memory overhead, ~30% compute overhead
   ```python
   model.encoder.gradient_checkpointing_enable()
   ```
3. **Reduce batch size** — obvious, but O(B) memory
4. **Reduce frames (T)** — O(T) memory; start with T=4–6 for testing
5. **Token budget reduction** — lower `compress_t` (currently 4)
   ```python
   cfg.compress_t = 2  # keep only 2 timesteps → 8× spatial resolution
   ```

### Speed optimizations
- **Compile the model** (torch 2.0+):
  ```python
  model = torch.compile(model, mode="reduce-overhead")  # ~10–20% speedup
  ```
- **Flash Attention** (if available, requires CUDA compute ≥ 8.0):
  ```python
  from flash_attn import flash_attn_func
  # (requires code changes to apply in fusion module)
  ```
- **Data prefetch** — ensure dataloader has enough workers
  ```python
  dataloader = DataLoader(dataset, batch_size=2, num_workers=4, pin_memory=True)
  ```

## Example training command (RTX 4090)

```bash
cd comevl_video

# install train deps
pip install torch transformers accelerate bitsandbytes peft

# run training (single GPU)
python train.py \
  --output_dir ./checkpoints \
  --batch_size 2 \
  --num_frames 8 \
  --learning_rate 1e-4 \
  --epochs 3 \
  --mixed_precision bf16 \
  --gradient_checkpointing true \
  --compress_t 4
```

## Tensor sizes during forward (B=1, T=8, H=W=384, d=1024)

| Tensor | Shape | Bytes (fp32) | Bytes (BF16) |
|---|---|---|---|
| video input | (1,8,3,384,384) | 112 MB | 56 MB |
| merged per-encoder | (1,8,16×16,1024) | 33 MB | 16 MB |
| fused | (1,8×16×16,1024) | 33 MB | 16 MB |
| after compress | (1,4×16×16,1024) | 16 MB | 8 MB |
| projector → d_llm | (1,256,1536) | 2 MB | 1 MB |
| LLM context (2K tok) | (1,2000,1536) | 12 MB | 6 MB |

**Activation memory during backward:** multiply by ~2.5–3× (intermediate activations + gradients).

## Gotchas & debugging

1. **"CUDA out of memory" even with small batch?**
   - Check: is gradient checkpointing enabled?
   - Check: are all 3 encoders actually frozen (`requires_grad=False`)?
   - Reduce `T` (num_frames) or spatial size (384 → 224)

2. **V-JEPA tubelet causes shape mismatch?**
   - V-JEPA halves time axis (time_factor=2). If you feed 8 frames, encoder outputs 4 timesteps.
   - Solution: use `TemporalAlign` (already in model); tune `target_t` in config.

3. **Loss not decreasing?**
   - Gates start at 0 (by design §4.7). First epoch might look flat.
   - Lr too high? Start with 1e-4, reduce to 5e-5 if unstable.
   - Check: are visual token shapes consistent across batch?

4. **Slow dataloader?**
   - Ensure video decoding is parallelized (`num_workers`).
   - Pre-resize clips to target resolution before training.
   - Avoid CPU→GPU copy bottleneck; use pinned memory.

## Next: write `train.py`

Once you decide on GPU config, I'll write a minimal `train.py` with:
- HF Trainer integration (or PyTorch loop)
- Checkpointing + resume
- Per-encoder learning rate scheduling (decay LLM, freeze encoders)
- Validation loop
