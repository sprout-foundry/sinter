# Inkling 2 Mini — speed findings

Measured on an M1 Max / 64 GB, greedy, MLX backend, checkpoint in
`~/.sprout-local/models/inkling-2-mini-4bit`.

## Decode

~14.2 ms per compiled step at a 300-token context. Through `Generate`:
~68 tok/s at a 378-token prompt, ~52 at 16K, ~44 at 30K.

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

## Prefill is the real cost, and it is structural

~280-300 tok/s on a 2K prompt, on every run (four distinct prompts, 6.6-7.3 s
each). The catalog's ~370 tok/s figure is the same order.

Compiling prefill does not help, but not for the reason an earlier version of
this doc gave. Measured on the same prompt, eager against the compiled
multi-row path (`PrepareCompiledVerify` + `ForwardVerifyCompiled`):

| rows | eager ms/token | compiled ms/token |
|---|---|---|
| 16 | 36.5 | **13.2** |
| 64 | 6.5 | 6.6 |
| 128 | **3.8** | 5.8 |
| 512 | **2.9** | 5.3 |

The compiled path is nearly 3x faster at 16 rows and they cross over around
64. Above that eager wins, because a 512-token chunk already amortises
dispatch and the closure's per-slot bookkeeping becomes overhead. Prefill runs
512-token chunks, so it is on the eager side of the crossover.

Chunk size is at its sweet spot already: 512 rows costs 2.88 ms/token and
1024 costs 2.95, so a larger chunk buys nothing. The cost is the loop: every
token makes 48 layer visits (24 layers, the 12 core layers run three passes),
each with its own KV and conv-state cache. A 2K prompt is ~96K layer visits.

## What vLLM does differently, and what transfers

vLLM reaches 380 tok/s per user with CUDA graphs, per-pass caches, prefix
caching and a DSpark speculator. We have the first three in some form. The
DSpark speculator is not in the MLX export, and on the numbers above it would
not help on this hardware anyway.

The remaining difference is hardware: vLLM's targets (B200, H100) have far
more memory bandwidth than an M1 Max, which is what a bandwidth-bound MoE
prefill is limited by. Nothing in the vLLM implementation suggests a software
change that closes that gap here.
