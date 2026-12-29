# Inkling 2 Mini — speed findings

Measured on an M1 Max / 64 GB, greedy, MLX backend, checkpoint in
`~/.sprout-local/models/inkling-2-mini-4bit`.

## Decode

~14.2 ms per compiled step at a 300-token context. Through `Generate`
(256 tokens, `MaxTokens` 4000):

| prompt | decode | peak memory |
|---|---|---|
| 400 | ~69 tok/s | 18.1 GB |
| 16K | ~64.5 tok/s | 19.9 GB |
| 50K | ~55.5 tok/s | 22.6 GB |
| 100K | ~47 tok/s | 27.1 GB |
| 124K | ~44 tok/s | 29.0 GB |

Benchmark with a realistic `MaxTokens`. The compiled step sizes its K/V
buffers at the prompt plus 1024 tokens of headroom, capped at prompt plus
`MaxTokens`, so a short `MaxTokens` gives tight buffers that real use never
has. The decode attention kernels skip the padding; MLX's attention reads it.

Per layer visit, timed as dependent chains of one kernel: the q/k/v
projection takes ~34 µs (~290 GB/s), expert gate_up ~72 µs (~330 GB/s) and
expert down ~41 µs (~290 GB/s). The router and the other small kernels take
4.5-10 µs each, against ~4.5 µs for any dependent launch. The
bandwidth-bound work is ~8.6 ms of the step. The rest is the ~15 small
dependent kernels of each of the 48 visits. Folding one of them into a
neighbour mostly moves its latency rather than removing it.

## Long-context decode

Every prompt up to the 128K context cap runs the compiled step, and its
global slots run the decode attention kernels rather than MLX's two-pass
attention. Past 64K prompts the step used to fall back to eager decode, and
past 32K keys to MLX's attention, which reads the whole buffer including the
padding: 7.6 tok/s at 100K, 25 at 50K. Teacher-forced KL against an fp32
reference on MLX's attention is the same at 50K keys (mean 2.0e-3) as at 16K
(1.8e-3).

At long context the attention kernel is bound by its arithmetic, not by its
K/V reads: with the loads replaced by constants it ran as long. The
first kernel spends a five-step `simd_sum` per key and query head on the
scores and a shuffle per key and head on the values. Past 8K keys a wider
kernel takes over: one simdgroup per (kv head, block) computes the group's
three query heads, sixteen lanes share a row so a score reduces in four
steps per two keys, and the softmax weights reach the value pass through
threadgroup memory. One global layer at 124K keys: 2.07 ms -> 1.60 ms,
about 320 GB/s of K/V against the ~340 GB/s an MLX reduction reads the same
buffers at. Below 8K keys the first kernel's three simdgroups per block fill
the GPU better, and the 40 local-layer visits per token keep it.

Past 8K positions the full-attention slots are stored in int8: each row's
codes with an fp32 scale, max |x| / 127, positions in groups of 32 so the
128-byte rows of codes stay aligned and a group's scales share one line.
Teacher-forced KL against the fp16 cache is ~4.5e-4 at 16K and 50K, a
quarter of what swapping the attention implementation alone moves it. With
int8 the score pass's lane reductions were the cost again (removing the
value pass saved 0.43 ms, the score pass 0.62, against ~0.37 ms of reads
each), so the scores split a row over eight lanes of sixteen channels
while the values keep sixteen of eight. Two other things mattered: one 8-
or 16-byte load per lane and row, not 4-byte ones, and the scales applied
per key in the lane-per-key phase rather than loaded by every lane of a
row. One global layer at 124K keys: fp16 1.58 ms, int8 1.09 ms. Below 8K
positions int8 would force the wide kernel, which decoded 0.7% slower at a
400-token prompt, so short buffers stay fp16 and a grow past 8K packs them.

What is left at 124K: ~9 ms of the ~23 ms step is the global attention,
still above the ~0.75 ms a call its int8 reads would take at bandwidth.
Computing the scores and value sums on simdgroup matrices, three query
heads padded to eight rows, is the remaining lever there.

## Speculation does not pay

From `zz_specprobe_test.go` (`SCRATCH_SPEC=1`), measured when a step took
29.4 ms:

| drafts k | verify cost | tokens/round | plain decode | verdict |
|---|---|---|---|---|
| 2 | 2.81x (83 ms) | 1.47 | 43 ms | 1.9x slower |
| 4 | 3.41x (100 ms) | 1.64 | 48 ms | 2.1x slower |
| 8 | 5.19x (153 ms) | 1.76 | 52 ms | 2.9x slower |

Verifying k tokens costs far more than one step, because each position routes
to its own experts and the pass reads several times the expert weights. The
n-gram drafter also finds no candidate on 69-89% of rounds. Even a perfect
drafter would need the verify pass to cost under one step.

This is why MTP would not help either, despite the checkpoint shipping
`mtp.safetensors` (54 tensors, 606 MB bf16, with `_ctx` projections and a
`fuse_weight`). The head would produce better drafts than the n-gram, but the
draft quality is not the binding constraint — the verify cost is.

## Prefill

Through `Generate`, time to first token is 29.3 s on a 16K-token prompt
(561 tok/s) and 56.2 s at 30K (535 tok/s). A synthetic 8K prompt prefills at
~620 tok/s (`zz_prefill_test.go`, `SCRATCH_PROMPT_LEN`). Peak memory at 30K
is ~23 GB. A 124K prompt takes 336 s (369 tok/s), peak 31.5 GB, the global
layers' attention growing with the context.

Prefill is compute-bound. Every token makes 48 layer visits (24 layers, the
12 core layers run three passes). At 30K the time per token splits as:

| work | ms/token | rate |
|---|---|---|
| expert gate_up + SwiGLU | 0.67 | ~6.3 TFLOPS |
| expert down | 0.35 | ~6.3 TFLOPS |
| attention (local + global) | 0.50 | 4.2 TFLOPS local, 5.9 global |
| q/gate/rel/sink/k/v projection | 0.26 | ~8.7 TFLOPS |
| o_proj and gate | 0.11 | ~8.3 TFLOPS |

Norms, convs, gates and adds take ~0.05 ms/token between them. The phase
profile (`zz_pfprof_test.go`) inserts an eval at each mark, and each mark
costs ~0.9 ms of sync, so the small phases read high in it.

What the prefill path does:

- **2048-token chunks.** The model reports `PrefillChunkTokens`. 4096 is ~3%
  faster for ~2.8 GB more peak memory.
- **One layer of GPU lookahead.** Each layer's output is queued with
  `AsyncEval` and the host waits on the previous layer, so the GPU never
  idles while the host builds the next graph. Waiting on the current layer
  left gaps. A depth of two layers gains nothing more.
- **Grouped expert GEMM** (`kernels_moe_gemm.go`). The routed pairs are
  sorted by expert. Each threadgroup multiplies a 32-row tile of one
  expert's segment by 128 columns of its weights, dequantized in the
  kernel. It runs ~6.7 TFLOPS against gather_qmm's 5.3-5.7, and against
  6.3 for MLX's fp16 `gather_mm` on weights dequantized ahead of time. The
  gate_up GEMM reads each pair's token row through the sort order and the
  down GEMM writes each row back to its pair's position, so neither a
  gather nor an unsort pass runs. Tile padding is ~11% of the work on real
  text.
- **Dense fp16 projections.** From 512 rows, the attention input and output
  projections dequantize their 4-bit weights to fp16 and run MLX's dense
  matmul, a third faster than the fp32 quantized matmul. The output stays
  fp16.
- **fp16 relative attention** (`kernels_attention.go`). A flash-attention
  kernel with the relative bias and the sliding window applied in place.
  Tiles beyond the bias extent on global layers skip the mask and the bias.
- **Fused short convs.** Each prefill short conv and its residual add is one
  kernel.

The fp16 steps were checked against an fp32 reference on a 16K prompt, with
the reference's greedy tokens teacher-forced for 100 decode steps
(`zz_kvkl_test.go`, `SCRATCH_KVKL_PF=1`). The production path's mean KL is
1.85e-3, with top-1 agreement on 97 of 101 tokens. Rounding the projection
outputs to bf16, the checkpoint's own dtype, gives 3.0e-3. Changing only the
chunk size from 2048 to 1024 gives 0.9e-3.

Tried, and no faster:

- Grouped GEMM: 64- or 16-row tiles, BK of 16 or 64, double-buffered
  threadgroup memory, half-precision dequant, and multi-row dequant per
  thread.
- Attention: 32-key tiles, a transposed K tile, Q in threadgroup memory, and
  64-query groups.
- An fp32 dense matmul on fp32-dequantized weights: within 1% of the
  quantized matmul.

Compiling prefill does not help either. The compiled multi-row path is
nearly 3x faster than eager at 16 rows. The two cross over around 64 rows,
and above that the closure's per-slot bookkeeping costs more than dispatch.

## What vLLM does differently, and what transfers

vLLM reaches 380 tok/s per user with CUDA graphs, per-pass caches, prefix
caching and a DSpark speculator. We have the first three in some form. The
DSpark speculator is not in the MLX export, and on the numbers above it would
not help on this hardware anyway.

Prefill here runs at 6-9 TFLOPS on GEMMs whose fp16 peak on an M1 Max is
~10. On a B200 or H100 the same work has tens of times the compute, so that
gap is hardware, not software.
