# Image input for sinter — implementation plan

**Status: all four steps implemented and committed. Images work end to end
through the HTTP server against a real model.**

| Step | State |
|---|---|
| 1. Image preparation | Done, parity-tested |
| 2. Vision tower | Done, component-parity verified; ~1% f32 drift documented |
| 3. Images into the language model | Done, tables match reference to 2.4e-7 |
| 4. Server | Done, verified over HTTP |

## Known issues (priority order)

1. **MLX parity is now verified.** Upgrading `mlx-c` to 0.8.0 (from 0.7.0) and `mlx` to 0.32.4 resolves the version skew that caused "no fused kernel is available" errors. The C wrapper's `force_fused=True` is now satisfied by the linked libmlx.
2. **The vision tower is not bit-identical** to the reference (documented in
   step 2).
3. **GGML pipelined decode crashes** on image prompts (and text prompts —
   pre-existing). Image prompts step aside from that path, so they are
   unaffected, but the underlying bug remains.
4. **Image prompts are not cached.** The cache key distinguishes images
   correctly, but image prompts neither store nor match a slot. The keying
   is in place for when a cache API that can snapshot a truncated prefix
   exists.

## Model architecture (Qwen3.5 VL checkpoint)

- **Vision tower:** depth 24, hidden 1024, 16 heads (head_dim 64), mlp 4096,
  GELU (pytorch_tanh), LayerNorm eps 1e-6, all with bias. Patch embed is a
  Conv3D over `[2, 16, 16, 3]`. `pos_embed` is a learned table of 2304
  entries, bilinearly interpolated per image. 2D RoPE, head_dim 64 → 32
  freqs, half-split, laid out `[h, w, h, w]`.
  Merger: LayerNorm(1024) → view to 4096 (2x2 spatial merge) → fc1 → GELU →
  fc2 → 2048 (text hidden).
- **Text side:** `mrope_section [11,11,10]`, `mrope_interleaved: true`,
  `partial_rotary_factor 0.25`, head_dim 256 → 64 rope freqs, 16 rotated.
  3 of 4 layers are DeltaNet (no RoPE, no positions).
- **Tokens:** `` 248053, `</image>` 248054,
  `` 248056. The tokenizer already encodes and decodes these correctly.
- **Processor:** rescale 1/255, normalize mean/std 0.5, bicubic (resample=3),
  dims rounded to a multiple of `patch*merge = 32`.

## Implementation summary

### 1. Image preparation (`llm/vision/image.go`)
`Decode(r io.Reader)` handles PNG and JPEG. `Preprocess(img, cfg)` does
smart_resize, bicubic resize, normalize to `(x/255 - 0.5)/0.5`, and patchify
into rows of `2*16*16*3` floats. Verified bit-identical against the reference
on no-resize images; small upscale images differ by ≤1/255 (CatmullRom vs
antialiased bicubic).

### 2. Vision tower (`llm/qwen35/vision.go`)
`loadVision(sf, prefix)` auto-detects key prefix (`vision_tower.` or
`model.visual.`). `forward(pixels)` runs patch embed, 2D RoPE, 24 blocks
(LayerNorm → attention → proj → residual → LayerNorm → fc1 → GELU → fc2),
and merger. Parity verified against transformers' `Qwen3VLVisionModel` with
documented numerical gaps (block 0: 2.7e-4, block 23: 9.9e-3, merged output:
0.017 mean abs error).

### 3. Text model integration
- **Interface:** `MultimodalArchitecture` interface with
  `ForwardPrefillMultimodal` in `llm/architecture.go`.
- **mRoPE:** `MRopePositionsFor` and `ApplyMRoPE` in `llm/mrope.go` — builds
  the `[11,11,10]` interleaved cos/sin table, applies 16 rotated dims of
  head_dim 256.
- **Prefill chunking:** `prefillInternal` respects image spans (image tokens
  and embeddings stay in one chunk).
- **Fast paths step aside:** pipelined decode, compiled decode, MTP, and
  prompt-lookup all disable when image tokens are present.
- **Cache keying:** `prefixSlot` gains `imageHash []byte` (SHA-256 over
  preprocessed pixel bytes). `bestPrefixSlot` requires both token prefix
  and image hash to match.
- **Model API:** `ChatMessage` gains `Images []Image`.
  `Model.GenerateMultimodal(ctx, prompt, images, cfg)` handles the full
  pipeline.

### 4. Server (`llm/openaisserver/server.go`)
`chatMessage.Content` accepts `{"type":"image_url", "image_url":{"url":"data:..."}}`.
Only `data:` URLs (no outbound fetch). Limits: 8 MiB per image, 8 images
per request, max prompt tokens after expansion.