# sinter — handoff

Last updated: 2026-11-29 21:30

Vision input works end to end on MLX and GGML, and the bugs that were
blocking it are fixed and released. This document is the forward plan:
what to do next, in order, with the measurements and dead ends already
established so they are not repeated.

## Where things stand

- **sinter v0.9.6** is tagged and pushed: v0.9.0's LFM3 / LFM3-VL
  architecture, the LFM3-VL-2B catalog entry (5-bit default since v0.9.2),
  the doubled-BOS fix, LFM3 compiled decode (+20-40% greedy decode),
  engine-level chunked prefill on both the fresh and prefix-delta paths
  (v0.9.5, see "Chunked prefill"), and LFM3-VL-2B as the suggested
  default below 24GB (it was explicit-only).
- **sprout** is on a sinter release with LFM3 registered, LFM3 tool
  declarations in the template's own format, and a vision path in the
  local provider gated on the loaded model.
- MLX is the product path (M1 Max, 64GB, 400 GB/s). GGML is secondary and
  has a known large-image instability (see Gotchas).

Shipped in this stretch: the MLX header/ABI fix, three bugs it unmasked, the
vision merger's missing biases, sharded-checkpoint `TensorShape`, the
per-image feature cache, and the image token cap (1024). Then the decode-path
defaults: pipelined decode is now opt-in and prompt-lookup is off, which
unlocks compiled decode as the default and is worth 5-10% on every model
measured. Then three bit-identical projection merges (DeltaNet inputs, routed
MoE gate/up, shared-expert inputs), and the cross-restart prefix store.

## Engine comparison

| engine | 4B | 35B-A3B | notes |
|---|---|---|---|
| sinter (compiled) | ~81 | ~63 | current default |
| sinter (eager) | — | 56.1 | `SINTER_COMPILED_DECODE=0` |
| llama.cpp (Q4_K_M) | 62.2 ± 0.8 | n/a | `llama-bench -p 0 -n 64 -r 3`, 4B GGUF |

llama.cpp is ~23% slower than sinter on the 4B. Its quant is Q4_K_M rather
than MLX 4-bit, so treat it as an order-of-magnitude check.

| model | prompt | mlx-lm | sinter | gap |
|---|---|---|---|---|
| Qwen3.5-2B-4bit | short (15 tok) | 185.6 | 158.6 | **−14.5%** |
| Qwen3.5-2B-4bit | long (2541 tok) | 177.5 | 141.6 | **−20.2%** |

The short-context gap (14.5%) is context-independent per-step overhead.
The context-dependent extra is ~6 points (~0.4 ms/token at 2541 tokens).
mlx-lm pays physics; sinter loses ~15%, so about 10 points of sinter's
loss is engine-specific and the rest is inherent.

**The honest position:** sinter's compiled path is the fastest decode
measured on this hardware.

## Do this next, in order

### 1. Decode efficiency — the cost model is measured, the ceiling is not

Compiled decode is now default-ON and worth 5-10%. The DeltaNet block's
four input projections are now one merged wide matmul (`llm.MergeLinears`),
bit-identical, worth +3%. The routed MoE `gate_proj` and `up_proj` merged
the same way (`llm.MergeLinearsAxis`), bit-identical, worth +2.2%.

**Where the ~15.4ms/token goes** (35B, short context, compiled):

| component | share | ms/token |
|---|---|---|
| MoE (40 layers) | **50%** | 7.61 |
| full attention (10 layers) | **35%** | 5.34 |
| DeltaNet block (30 layers) | 7% | 1.06 |
| vocabulary head | 6% | ~0.9 |

The MoE block is the largest single op group (~5.6ms/token isolated across
40 layers), reading 12.6MB at 90 GB/s. The `gather_qmm` slot sweep shows
k=1 and k=8 cost the same, so the cost is per-call fixed overhead, not
bytes — and that overhead is inside MLX, not reachable from Go.

Full attention is 2.66ms of real GPU work per token (266µs/block, 51 GB/s),
plus ~2.6ms of critical-path latency. The isolated block is 8x off its
400 GB/s floor. Two measured differences from mlx-lm: the additive mask
mlx-lm avoids by keeping its cache exact-length (0.64ms/token), and the
full-capacity `Where` scatter (~0.29ms).

**Key findings (all measured, all actionable):**
- The fused gated-delta kernel is worth **+14%** over the ops loop (already
  the default). The lever is bytes written to intermediate buffers, not
  launch count.
- Merging the four DeltaNet input projections into one matvec is +3%.
- Merging full attention's q/k/v measured +0.4% and was reverted (the
  lever stops paying outside the DeltaNet block).
- Op count on small tensors is free (640 extra ops measured 63.0 vs 64.4
  tok/s). Fusing per-layer norm chains would buy nothing.
- Closure staging is not a cost (73µs dispatch, 1ms per-token apply hidden
  behind 12ms of GPU).
- The vocabulary head is ~0.9ms, not the problem. The DeltaNet block is
  1.1ms, not 4.5ms as previously attributed.

**Full attention is the anomaly worth chasing next:** 10 layers, 136MB of
weights, 5.3ms — 26 GB/s, the worst effective bandwidth in the model.

### 2. Consider lowering the image cap to 512

Only after 1. `DefaultImageMaxTokens` is 1024 (`llm/openaisserver/multimodal.go`).
Dropping to 512 halves image prefill:

| image tokens | 35B prefill | 2B prefill |
|---|---|---|
| 987 (cap 1024) | 4055ms | 1369ms |
| 495 (cap 512) | ~2100ms | ~650ms |

Quality: 495 tokens still transcribed the 1080x2340 screenshot correctly on
the 2B, and the 4B is fine at every size tested. The risk is dense text
and small UI labels. This is a quality/latency tradeoff, so it needs a
decision, not a default flip.

## Just shipped — cross-restart prefix persistence

`llm/prefix_store.go` persists the warm system-prefix KV slot under
`${SINTER_CACHE_DIR:-${XDG_CACHE_HOME:-~/.cache}/sinter}/prefix/<model
fingerprint>/`, and both `WarmSystemPrefix` and `Generate` restore it.

35B, same prompt, greedy, separate processes:

| | warm step | first-turn total | tokens |
|---|---|---|---|
| cold (empty store) | 8315ms | 8742ms | `[271 17 10 17 283 220 19]` |
| warm (restored) | 36ms | 395ms | `[271 17 10 17 283 220 19]` |

**Identical token ids** are the correctness proof. The 116MB slot file
reads back in ~40ms (unified memory).

Design constraints worth keeping:
- **Only the warm prefix is persisted.** Persisting each conversation's own
  slot would rewrite hundreds of megabytes per turn.
- **Matching is stricter than a hash.** The stored token sequence is compared
  exactly and must be a true prefix; `imageKey` and `posDelta` must match.
- **The fingerprint covers the code, not just the weights.** It hashes
  `config.json` and `tokenizer.json`, plus each safetensors shard's name,
  size and mtime, plus `prefixCacheEpoch`. Bump that constant on any change
  to rope, norms or the recurrent kernel.
- **A bad file is a cache miss, never an error.** Fingerprint mismatch,
  wrong layer count, truncated payload and an absurd declared token count
  all fall through to a normal prefill.
- **`SINTER_PREFIX_DISK=0`** disables it; `SINTER_CACHE_DIR` relocates the
  root.

## Just shipped — LFM3 / LFM3-VL

`llm/lfm3/` runs Liquid AI's LFM3 text models and LFM3-VL (text + vision
tower) on MLX and GGML. mlx-vlm 0.8.1 is the reference; the live parity
tests (`llm/lfm3/*_live_test.go`) compare logits against its dumps when the
model is present (`lfm3-vl-2b-4bit`, `/tmp/sprout/lfm3/*.npz`).

| check | max abs diff | mean | result |
|---|---|---|---|
| text prefill, 17 tok | 0.156 | 0.015 | same argmax |
| greedy decode, 24 steps | — | — | 24/24 tokens match |
| vision features, tower+projector | 0.014 | 0.0005 | — |
| image+text prefill, 83 tok | 0.138 | 0.028 | same argmax |
| long prompt, 476 tok (whole / chunked) | 0.125 / 0.156 | — | same argmax |

Details that cost time to establish and are easy to get wrong:

- **Vision RoPE** uses `theta**(-2i/32)` (negative exponent, 16 freqs) and
  lays angles out as `[h·f | w·f]` then duplicates: `concat([a, a])`.
- **Patch merge order.** Pixels arrive in merge-block order (`my,mx,dy,dx`).
  The vision conv writes with reshape `[H/m,W/m,m,m,C]` + transpose and
  reads with `[H/m,m,W/m,m,C]` + transpose. The reference's sanitize
  transposes are no-ops for this checkpoint (on-disk conv weights are
  already MLX layout).
- **Conv1D wants `[B,L,C]`** (NLC) — no transposes needed; weight `[C,k,1]`,
  groups=C.
- **Three-way split** of `in_proj` uses `Slice`; `SplitAxis` with one index
  is an equal split and would corrupt the split.
- **KV cache first write uses `Store`**, later writes `AppendWindow`; the
  reverse order leaves the first window empty.
- **Chat template:** BOS `<|startoftext|>`, `<|im_start|>role\n…<|im_end|>\n`,
  past assistant turns get `<think></think>` when thinking is off, cue
  `<|im_start|>assistant\n` + `<think>` (on) or `<think></think>` (off).
  Tool calls use `<function=NAME>…</function>`; sprout's
  `pkg/localmodel/local_provider_toolcalls.go` already parses that shape.
- **Discriminator** is `<|im_start|>` + `<|startoftext|>` + `<think>` as an
  added token. LFM2 has no `<think>` (it has `<|cot_start|>`); Qwen3.5 and
  MiniCPM5 have `<think>` but no `<|startoftext|>`.
- **Thinking off is the default**, matching mlx-vlm; `FormatChatThinking(msgs,
  true)` gives the open `<think>` cue.

Shared-engine changes other architectures may reuse: `ModelConfig` carries
the LFM3 fields (conv cache, sandwich norm, attention gate, per-layer-type
rope); `FormatChat` dispatches LFM3 before LFM2; the `lfm3_vl` config
unwraps the nested `vision_config` plus image-token and projector fields;
and the optional `ImageMarkerText` interface lets a model supply its own
image marker (`<|vision_start|><|image|><|vision_end|>` for LFM3-VL).

**Doubled BOS, fixed in v0.9.1.** The LFM2 and LFM3 templates open with
`<|startoftext|>`, which tokenizes as BOS; the engine then prepended BOS
again. Measured against the reference: the doubled BOS shifts last-position
logits by max 1.19 / mean 0.119, versus 0.156 / 0.015 single — eight times
the noise floor, on every prompt. Generation and `WarmSystemPrefix` now
skip the prepend when the encoded prompt already starts with BOS.

### LFM3-VL-2B quants under agentic load

LiquidAI ships official MLX bf16/8/6/5/4-bit. Scored through sprout's real
`LocalProvider` (greedy, scripted tools, 8 scenarios: single call, typed
args, error recovery, no-matching-tool, stop-after-answer,
write-then-verify, vision→color tool, vision→OCR tool). Harness:
`pkg/localmodel/lfm3_agentic_live_test.go` in sprout,
`SPROUT_LIVE_AGENTIC=1`.

| variant | size | passed | well-formed | = bf16 calls | decode |
|---|---|---|---|---|---|
| bf16 (ref) | 3.6 GB | 7/8 | 8/8 | — | ~15 tok/s |
| 8bit | 2.1 GB | 7/8 | 8/8 | 8/8 | 69 |
| 6bit | 1.7 GB | 7/8 | 8/8 | 8/8 | 76 |
| 5bit | 1.5 GB | 7/8 | 8/8 | 8/8 | 77 |
| 4bit | 1.5 GB | 5/8 | 8/8 | 6/8 | 80 |

- **Formatting never breaks**: 8/8 well-formed at every width, zero
  malformed `<function=` calls. The one common miss (`error_recovery`,
  2/3 steps) is a base-model limit — it lists the dir and stops instead of
  reading on — identical on bf16.
- **8/6/5-bit are indistinguishable from bf16** on tool choice, arguments
  and answers.
- **Vision→tool binding is marginal at 2B on every quant**: across four
  prompt phrasings, each of 4/5/6-bit misses exactly one (a different one
  each). When they call, the argument is always right — the tower sees
  correctly at every width; deciding to call is what wobbles. Prompts that
  name the tool and action plainly work on all variants. 4bit also
  *claims* it called the tool without emitting a call.
- **5bit is the pick**: bf16-equivalent behavior at 1.5 GB.

### Cross-model comparison in sprout (M1 Max, 64GB)

Same harness for every model, through sprout's real `LocalProvider`
(production prompt path, thinking off, greedy): 9 agentic scenarios scored
on outcome (final answer carries the key fact, task state right where
there is one, finished inside 8 turns; identical tool called 3× in a row
counts as a loop) and 10 no-tool quality probes scored by regex on the
answer. Harness: `pkg/localmodel/model_compare_live_test.go` in sprout,
`SPROUT_LIVE_COMPARE=1`.

| model | agentic | quality | loops | agentic wall | 30K recall | short turn |
|---|---|---|---|---|---|---|
| lfm3-vl-2b-5bit | **8/9** | 7/10 | 0 | **103 s** | **50 s** | **3.9 s** |
| qwen3.5-4b-4bit | 9/9 | 8/10 | 0 | 177 s | 102 s | 6.7 s |
| qwen3.5-9b-4bit | 9/9 | 8/10 | 0 | 292 s | 166 s | 12.6 s |
| qwen3.6-35b-a3b-4bit | 9/9 | **10/10** | 0 | 363 s | 193 s | 41.8 s |
| inkling-2-mini-4bit | n/a | n/a | — | — | — | — |

- **LFM3 is 1.7–3.5× faster than every alternative** and 3.5 GB at a 30K
  context. Its one agentic miss is scope, not recovery: asked to *tell
  the cause* of a failing test, it reads the file, finds the bug, and
  then keeps going to *fix* it (`edit_file, write_file, edit_file,
  shell_command, search, list_dir`) until the turn cap, never answering.
  The 9b and 35b-a3b run, read, state the cause and stop; the 4b answers
  from the compiler error without reading the file at all.
- **Quality probes LFM3 misses**: 17×23−45 (says `391`: right product,
  never subtracts), "git command to discard one file" (`git checkout
  --a`, dropped the space), and primary-colors JSON (lists green). The
  other three miss the arithmetic too (334/351) and two of them the
  colour question — the probe where LFM3 alone loses is the git command.
- **Early harness lesson, twice.** (1) The first run scored LFM3 6/9 with
  3 loops because `list_dir`/`repo_map` were declared as tools but
  answered "unknown tool". With plausible answers, LFM3 orients with
  `list_dir` then reads. (2) `cmd_fail_recover` returned `undefined:
  strings` for a file that *did* import strings; every model hit the
  contradiction, LFM3 thrashed on it for 8 turns (correctly — the file
  ruled out the obvious cause), and the Qwens "passed" by answering
  without reading. The fixture now has a real missing import. A small
  model's perseveration is often the environment returning nonsense.
- **inkling-2-mini does not run through sprout**: it loads, then returns
  empty output on every probe (agentic and plain questions alike),
  generating to the token cap without a stop token. Not a quality result
  — the provider's prompt/tool path does not fit its template yet. It is
  also 34 tok/s decode and 39 GB peak at a 3K context (sinter direct),
  so it stays explicit-only.
- Two probes are reported but unscored: the off-by-one review is
  ambiguous (0..n is a legitimate sum), and nobody counts 11 `error`s
  correctly (answers 10/12/15 or a ramble).

### LFM3 quant does not matter above 4-bit

The same cross-model harness across all five LFM3-VL-2B exports:

| quant | size | agentic | quality | 30K recall |
|---|---|---|---|---|
| 4bit | 1.5 GB | 8/9 | 9/10 | ok |
| 5bit | 1.5 GB | 8/9 | 7/10 | ok |
| 6bit | 1.7 GB | 8/9 | 8/10 | ok |
| 8bit | 2.1 GB | 8/9 | 8/10 | ok |
| bf16 | 3.6 GB | 8/9 | 8/10 | ok |

- **Agentic is flat at 8/9 from 4-bit to bf16**, zero loops, the same
  `cmd_fail_recover` miss everywhere. bf16 is the ceiling and the ceiling
  has every failure the default has — the scope overrun above, arithmetic
  that stops mid-step (5-bit writes `391` for 17×23−45: right product,
  no subtraction), `git checkout --a` (bf16 is the *most* wrong; 4-bit the
  only one correct), RGB for "primary colors" (all five). None of these is
  a precision problem.
- The quality spread (7/8/9) is noise on ten probes with no monotonic
  trend: 4-bit "wins" only by not fumbling the git question.
- The one boundary that matters is 4→5 bit, and the tool battery is what
  sees it (4-bit drops calls). **5-bit stays the pick.**

### The system prompt is not a lever for LFM3

Tested directly. Three system prompts — the production lite prompt, lite
+ a "Finishing Rules" block written against LFM3's exact failures (carry
multi-step work to the final value; after a failure find the cause once
and stop; never repeat a returned call; exact commands; last turn is
always a plain-text answer; answer the question as asked), and a
one-third-shorter rewrite of lite with the same rules — produced
**byte-identical tool-call sequences** and the same three quality
failures on greedy decode. On the fixed `cmd_fail_recover` all three ran
`shell_command,read_file,edit_file,write_file,edit_file,shell_command,
search,list_dir`; on the arithmetic all three said `391`.

LFM3-VL-2B takes the *schema* from the system prompt (right tools, right
arguments, every time) and ignores its *behavioural* guidance. Prompt
engineering is a dead end for this model; the levers that remain are
model choice, decoding, or harness guardrails (turn caps, off-task
detection). The lite prompt stays as it is.

### The sprout adapter fixes the scope failure

Prompting was a dead end, so the fix is a LoRA. Trained on sprout agent
sessions rendered in the LFM3 chat template (tool-call format included)
and gated on held-out sessions — pipeline, gate and proof in
`sprout-training-data/docs/LFM3_SFT_PROOF.md`. Through the same sprout
battery:

| | agentic | quality | the `cmd_fail_recover` trajectory |
|---|---|---|---|
| base | 8/9 | 7/10 | `shell_command,read_file,edit_file,write_file,…,search,list_dir` — repairs, never answers |
| **adapter** | **9/9** | **9/10** | `shell_command,read_file` → states the cause, stops |

Held up across the full battery, a held-out scope test, the vision path
and latency (no decode-speed cost). Vision, the 30K-context recall and
the quant-flatness results above are all *base-model* numbers; the
adapter doesn't change them.

**Shipping it.** `CatalogModel.Adapter` names a LoRA in a sprout-owned
HF repo (`SproutFoundry/lfm3-sprout-adapters`), pinned by sha256.
sprout's `EnsureModel` fetches it into the model dir under its bare name
after the base download, and — the part that matters — **also on an
install that predates it**: `NeedsDownload()` is true when the weights
are present but the adapter isn't, so the boot path fetches a 5 MB file
instead of re-downloading 1.5 GB. That fetch is best-effort on an
installed model (offline must not stop a model that ran yesterday), and
a file that fails the pin is removed before any fetch so the loader can
never merge an unverified adapter. The repo is the first under the
`SproutFoundry` HF org; `scripts/publish_lfm3_adapter.sh` in
`sprout-training-data` creates, uploads and verifies against the catalog
pin. It is private until the org owner makes it public — anonymous
downloads (every end user) 404 until then.

### LFM3 compiled decode

LFM3 was the only MLX architecture without a compiled decode closure, so
every greedy step re-walked the graph from Go. On a 2B model that per-step
dispatch overhead is a large share of each step, which is why the win is
bigger here than on the large models:

| prompt | eager | compiled | |
|---|---|---|---|
| ~20 tok | 137 tok/s | 164-196 tok/s | +20-40% |
| ~330 tok | 138 tok/s | 192 tok/s | +39% |

`llm/lfm3/compiled_decode_{mlx,body_mlx}.go`, modeled on qwen2's. Two
things qwen2 does not have, both handled in-graph so every trace shape is
constant:

- **Conv layers** carry a `[1, kernel-1, hidden]` window. The closure
  input is the window, the conv sees `[window ‖ u]`, and the output window
  is `[window[1:] ‖ u]` — a fixed-shape shift, no host write.
- **Sliding-attention layers** attend over the whole padded buffer behind
  a band mask (`pos-window+1 <= idx <= pos`) instead of slicing K/V per
  step. The band is the sum of two `-inf`/`0` masks, since the mlx binding
  exposes no logical AND.

Parity follows the engine standard (`llm.TestCompiledDecodeParityLiveModel`):
compiled must run, be deterministic, and be coherent; token identity with
eager is asserted on a short prompt (300/300 through the window boundary)
and reported, not asserted, on a long one. The long prompt agrees for ~130
tokens and then flips a close argmax — eager attends over a sliced window,
compiled over a masked fixed-capacity buffer, and the Steel kernel
accumulates bf16 partial sums in a shape-dependent order. Measured on one
step: logits maxDiff 0.0625, meanDiff 0.0087 (below the quantization noise
floor), argmax equal.

Gotchas found on the way:

- `cache.CachedLen()` reports 0 right after a Store-prefill; the engine's
  `promptLen` argument is the authoritative count. The eager buffers are
  also over-allocated past the real tokens, so copy the first `promptLen`
  rows only.
- `mlx.SliceUpdate` hardcoded 4 unit strides, so it rejected the 3-D conv
  window. It now derives strides from `len(start)` and asserts the index
  count matches the array's rank. Behavior-preserving for every existing
  4-D caller (qwen2/qwen35 parity tests pass).
- The compiled and GPU-argmax paths both require `Temperature == 0 &&
  RepetitionPenalty == 0`. `DefaultGenerateConfig` is 0.6 / 1.1, so any
  caller using defaults gets neither — sprout's local provider already
  forces both to zero.

## Chunked prefill

The engine slices every text prefill into 512-token chunks
(`prefillText`, `SINTER_PREFILL_CHUNK` overrides, 0 disables) and clears
the MLX buffer pool between them. MLX evaluates a forward as one lazy
graph, so a whole-prompt pass keeps every layer's intermediates live at
once and the pool never returns them. LFM3-VL-2B, 30K prompt: peak 16.5 →
4.2 GB, prefill 38.7 → 26.2 s (swap pressure gone), decode 95 → 114 tok/s.
Throughput is flat from 128 to 4096 (measured), so 512 only costs peak.

This covers **both** prefill paths: a fresh prompt and the prefix-cache
delta (`ForwardPrefillFrom` over a restored slot). The delta is the one
that matters in an agent loop — every turn after the first is "cached
system prompt + new tool output", and the tool output is what grows. The
first cut only chunked the fresh path; sprout's e2e battery still crashed
at 113 GB on a 30K tool result because that turn restored the warm system
prefix and ran the delta as one forward. Parity: `TestPrefillChunkParityLive`
and `TestPrefillChunkParityDeltaLive` (greedy tokens identical to
single-pass, 6000-token prompt, fresh and over a warm slot).

Image prompts and the multimodal held-back tail still run whole.

## Measured baseline — do not re-measure

qwen3.6-35b-a3b-4bit on M1 Max, compiled decode (the current default):

| scenario | prefill | decode |
|---|---|---|
| short turn | 94ms | 61 tok/s |
| system prompt, 2541 tok | 8489ms (299 tok/s) | — |
| conv delta, ~177 tok | 604ms | 49 tok/s |
| image, 987 tok | 4055ms | 21.7 tok/s |

Qwen3.5-2B-4bit: prefill ~1736 tok/s, decode ~141 tok/s (compiled), image
987 tok → 1369ms. qwen3.5-4b-4bit: 81 tok/s (compiled).

**Already ruled out by measurement:**
- Prefill chunk size (swept 128→4096; throughput is flat)
- Kernel fusion (`SINTER_COMPILED_DECODE_MODE=fuse` is +2-3% at short
  context, within noise at 2541 tokens)
- Delta kernel threadgroup count (measured 54.7/54.6/53.8 tok/s)
- Pipelined decode (measures the eager number; slower than compiled)
- Prompt-lookup (slower than compiled; 362 of 414 decode steps found no
  n-gram candidate)
- MoE expert dispatch being the dispatch's fault (k=1 and k=8 cost the
  same, so the cost is per-call fixed overhead)
- Sampling path (greedy/no-penalty vs defaults is identical)
- Closure staging (73µs dispatch, 1ms per-token apply hidden behind GPU)
- Caching the compiled closure across turns (under a millisecond)
- MTP (none of the three checkpoints ships MTP tensors)

## Don't redo

- **MLX ABI skew is fixed.** Vendored headers are now mlx-c v0.8.0 and match the installed `libmlxc` 0.8.0. If a `no fused kernel` or `non-empty mlx_stream` error reappears, check the header version against the installed library *first*.
- **The vision merger's biases are applied** (`mergerFC1B`, `mergerFC2B`).
  Guarded by `TestMergerAppliesBias`.
- **Sharded checkpoints work** (`TensorShape` routes through the owning
  shard). Guarded by `TestShardedTensorShape`.
- **The reference harness is only trustworthy for the vision tower.** It
  produces degenerate text at every image scale. Do not read its generated
  text or logits as ground truth; its tower dumps are usable.

## Gotchas that cost time

- **Large image prefills abort on GGML.** A 987-token image dies in
  `gatedDeltaNet.forward`'s `z` reshape (`GGML_ASSERT`), and with
  `SINTER_GGML_DEBUG=1` it fails earlier in the prefix snapshot. Small
  images are fine and the same request is correct on MLX.
- **Under `-tags ggml`, two large-image tests crash on clean HEAD** with
  `fault 0x187d3c5e8`: `TestImageCacheHitSkipsPrefill` and
  `TestImageRequestLiveModel`. Same instability as the large-image abort,
  not a regression.
- **The `llm` package's own tests import only the MLX backend**, so
  `go test -tags ggml ./llm/` fails four tests with "no GPU backend
  available". Test the `llm` package on MLX; use the ggml tags for
  `llm/vision`, `llm/mropeparity` and `llm/openaisserver`.
- **An ablation that breaks the graph's dependency chain is invalid.**
  Replacing the vocabulary head's output with a constant made decode
  appear to run at 2.21ms/token — below the 3.65ms floor implied by the
  model's own weight bytes, which is impossible. Always check an ablation
  against the bandwidth floor before believing it.
- **Benchmark on a quiet machine.** Every decode number is decode-only
  tok/s from a greedy run. A concurrent `tsc --noEmit` or a transcription
  job moved the same measurement by 2x, and load average above ~10 makes
  the numbers unusable. Check `sysctl -n vm.loadavg` first.
- **`ThinkingTokens` defaults to false**, so a prompt that makes the model
  think emits zero tokens through `onToken` and a scratch harness reports
  "0 tok". Set `cfg.ThinkingTokens = true` in harnesses that count tokens.