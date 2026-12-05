# Qwen4-35B-A3B native port — plan

Target: run `mlx-community/Qwen4-35B-A3B-4bit` (32.2 GB of weights, ~30 GiB
resident) in sinter with logit parity against the mlx-lm reference
(`mlx_lm/models/qwen4_exp`, PR #2140).

Size, despite the name and a 4-bit checkpoint: about 56B parameters. The
routed experts are 32B (18.1 GB); the per-layer n-gram embedding tables are
another 20B (11.5 GB — 16 tables of ~10M rows in each of two PLE layers);
the bf16 vision tower is 0.9 GB.

Architecture: `Qwen4MoeForConditionalGeneration`, text `model_type: qwen4_moe_text`.
This is the Qwen3.8-Flash-Next (`qwen4_exp`) design at Qwen3.6-35B-A3B dims.

## Shape

| Aspect | Value |
|---|---|
| hidden / layers | 2048 / 40 (30 Gated DeltaNet + 10 full attention, interval 4) |
| Full attention | 16 Q heads, 2 KV heads, head_dim 256, partial RoPE 0.25, theta 1e7 |
| DeltaNet | 16 K heads x 128, 32 V heads x 128, conv kernel 4, sigmoid output gate |
| MoE | 256 routed (top-8) + 1 shared, intermediate 512 |
| Hyper-connections | 4 residual streams, low-rank 256 |
| PLE | layer 1 (0-based), 16 hashed n-gram tables, n-gram 3, 8 heads per n-gram order |
| QSA indexer | on the 10 attention layers, compress 4, budget 2048 |
| Vocab | 248320, untied lm_head |
| Norm eps | 1e-6 |

## What is new relative to `llm/qwen35`

- **Hyper-connections** replace the single residual stream and every layer norm.
  Each layer has two `GatedResidual` blocks (`attn_hyper_connection`,
  `mlp_hyper_connection`); a final `hyper_connection_mixer` replaces the final norm.
- **PLE** (partial length extrapolation) adds an n-gram embedding lookup to layer 1.
  Hashing runs on the host (token ids are known there) and feeds row gathers.
- **QSA indexer** selects key blocks once the context exceeds the 2048 budget.
- The DeltaNet output gate is `sigmoid`, not `silu`.

DeltaNet, MoE and gated attention are ported from `qwen35` into a new `llm/qwen4`
package. They are copied rather than shared: `qwen35` carries compiled, MTP and
vision paths that a refactor would put at risk.

## Status

Text model and vision tower are implemented and verified against mlx-lm PR #2140
(`mlx_lm.models.qwen4_exp`) on the 4-bit MLX export:

- Text, layer by layer: per-layer relative error 0.028 (layer 1) rising to 0.12
  (final norm), logits 0.114, argmax and 7 of the top 8 match the reference.
- Vision tower against a float32 NumPy reference on the same weights: 2e-5 after
  27 blocks and the 2x2 merge.
- End to end through `llm.NewModel` + `GenerateMultimodal`: an image prompt
  produces an accurate description (image_live_test.go, gated on
  `SINTER_VISION_MODEL`).
- Chat template: byte-for-byte against the model's own chat_template.jinja
  as rendered by transformers, over 22 conversations (effort line, kept
  reasoning, tool declarations, tool calls and results, both cues).
- Tool calling through the OpenAI server with the real model: a weather
  question with a `get_weather` tool comes back as a parsed tool call with
  the right city (tool_call_live_test.go).
- Long context: a fact planted at the top, middle or end of 3K, 6K,
  12K and 24K tokens of filler is returned exactly every time, and a
  decoy planted just before the question is ignored. So dense
  attention past 2048 retrieves on this test. It is one fact in
  repetitive filler, so it shows the missing selection costs
  nothing here, not that long-context output matches the
  reference; `ContextLength` still reports the engine's 128K cap.
- Decode speed: 46 tok/s steady with compiled decode, 41 without
  (+13.5%), greedy, short prompt. The first generation of a session is
  about 5% slower on either path. Prefill of a 24K-token prompt is about
  45 s. Prompt-lookup speculation does nothing here: the model does not
  implement `ForwardPrefillArgmaxAll`, so every step falls back to a
  plain decode. The MTP head is the remaining speed work, and on a MoE it
  is not obviously a win: verifying k draft tokens routes each position
  to its own experts, so one pass reads several times the expert weights
  a single-token step reads.

Porting bugs this parity work caught, worth re-checking on the next arch:

- PLE n-gram hashing must give each head its own n-gram size; giving every head
  the full hash looks plausible and is wrong.
- `rmsEps` for QK-norm must carry the quantization scale squared.
- The vision tower must not retain the load-time stream: the engine runs
  inference on its own locked OS thread, where that stream is not registered.
- `GatherAxis` sliceSizes needs one entry per dim of the source, not of the
  index.

Chat-template details worth knowing:

- Qwen4's template also carries the `preserve_thinking` markers that
  identify the Qwen3.8 family, so without a Qwen4-specific check it was
  detected as 3.8 and prompted with the wrong cue. Detection keys on the
  effort line's exact expression and is checked first.
- Tools are declared inside the first system turn, so a cache-warming
  prefix must be rendered with the tools (`FormatChatPrefixTools`) or it
  never matches a tool-using prompt.
- Tool results are rendered in call order when every result names a call
  of the preceding assistant turn, and in arrival order otherwise.
- Tool schemas are serialized the way a Jinja `tojson` does (key order,
  `", "` separators, non-ASCII as written), since the model reads the
  schema verbatim.

Remaining: QSA sparse selection past 2048 (phase 2), MTP (phase 4), video
inputs (phase 3).

## Phases

### Phase 1 — text model, exact up to 2048 context

- `config.go`: text_config fields, layer types, PLE / hyper-connection / indexer settings.
- `weights.go`: `model.` prefix, embedding, quantized linears, PLE tables, mixer.
- `delta.go`, `delta_kernel.go`: Gated DeltaNet with sigmoid gate (fused Metal kernel).
- `moe.go`: 256-expert top-8 router plus shared expert.
- `hyper.go`: hyper-connections and the final mixer.
- `ple.go`: n-gram hashing, tables, key/value projections, dilated short conv.
- `attention.go`: gated attention with QK-norm, partial RoPE. Dense causal, which is
  exact while the context fits the 2048 budget — the reference disables selection there.
- Tests with synthetic weights; live parity against mlx-lm PR #2140.

### Phase 2 — QSA sparse selection past 2048

- Indexer (`index_qk_proj`, q/k norm, block-pooled keys with RoPE, ReLU scores, top-512 blocks).
- Gather selected K/V, SDPA with a boolean mask.
- Cache storage for indexer keys.

### Phase 3 — tokenizer, chat template, thinking and tool-call parsing

Done: `llm/qwen4_template.go` (detected from `chat_template.jinja`), the
ordered-JSON renderer it needs for tool schemas (`llm/json_ordered.go`),
and the OpenAI server's native tool path, which now carries a request's
tool calls and results through as structured messages for every
architecture whose template declares tools itself.

### Phase 4 — MTP head, vision tower, compiled decode

Done: the vision tower (`vision*.go`, exact against a numpy reference) and
compiled decode (`compiled_*.go`, token-identical to eager over 64 tokens).
Open: the MTP head.

### Phase 5 — catalog entry, README

## Cache state

Each layer needs one `llm.KVCache` slot. Linear layers keep the DeltaNet recurrent and
conv state; the PLE layer also needs its n-gram context and conv state; attention
layers keep K/V (plus indexer keys in phase 2).
