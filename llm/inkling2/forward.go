//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// prefillChunk is the longest span one forward pass runs; chunked, each pass
// extends the cache the way a delta prefill does. The fused attention kernel
// materializes no scores, so the bound is the experts' working set, and a
// longer chunk fills the expert matmul tiles better. The op-by-op attention
// materializes [heads, chunk, context] scores and takes gatheredPrefillChunk.
const (
	prefillChunk         = 2048
	gatheredPrefillChunk = 512
)

// PrefillChunkTokens is the span one forward pass runs, so the prompt
// driver hands over chunks this long rather than its default.
func (m *Model) PrefillChunkTokens() int {
	if m.b.Name() != "metal" || !fusedPrefillAttention() {
		return gatheredPrefillChunk
	}
	return prefillChunk
}

// prefill runs ids through the decoder in chunks of at most
// PrefillChunkTokens, returning the last position's logits. Without a cache
// there is nothing to carry between chunks, so the sequence runs whole.
func (m *Model) prefill(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) ([]float32, error) {
	prefillChunk := m.PrefillChunkTokens()
	if n, ok := llm.PrefillChunkOverride(); ok {
		prefillChunk = n
	}
	if cache == nil || seqLen <= prefillChunk {
		return m.forward(ids, seqLen, startPos, cache, true)
	}
	shape := ids.Shape()
	var logits []float32
	for done := 0; done < seqLen; done += prefillChunk {
		n := min(prefillChunk, seqLen-done)
		chunk, err := m.b.Slice(ids, []int{0, done}, []int{shape[0], done + n}, []int{1, 1}, m.s)
		if err != nil {
			return nil, fmt.Errorf("inkling2: prefill chunk at %d: %w", done, err)
		}
		last := done+n == seqLen
		logits, err = m.forward(chunk, n, startPos+done, cache, last)
		chunk.Free()
		if err != nil {
			return nil, fmt.Errorf("inkling2: prefill chunk at %d: %w", done, err)
		}
		if !last {
			// MLX pools freed buffers; return them between chunks so the
			// peak stays at one chunk's working set.
			if err := m.b.ClearCache(); err != nil {
				return nil, fmt.Errorf("inkling2: prefill chunk at %d: clear cache: %w", done, err)
			}
		}
	}
	return logits, nil
}

// forward is the whole decoder. startPos is the absolute position of the
// first token in ids. Without needLogits it only extends the cache.
func (m *Model) forward(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache, needLogits bool) ([]float32, error) {
	cfg := m.cfg
	defer m.freePrefillTables()
	defer m.drainPrefillQueue()

	h, err := m.w.embedTokens.Lookup(ids, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: embed: %w", err)
	}
	defer h.Free()

	// The gather preserves the id array's rank; flatten to [B, L, hidden].
	h, err = m.b.Reshape(h, []int{1, seqLen, cfg.HiddenSize}, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: embed reshape: %w", err)
	}
	defer h.Free()

	h, err = m.o.rmsNorm(h, m.w.embedNorm, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("inkling2: embed norm: %w", err)
	}
	defer h.Free()

	// Image prefill: replace the placeholder rows with the vision tower's
	// output. The embeddings computed for those positions are discarded —
	// the tower's features take their place, bypassing the embed norm as
	// the reference does.
	if m.imgFeatures != nil {
		spliced, err := m.spliceImageFeatures(h, seqLen)
		if err != nil {
			return nil, err
		}
		h.Free()
		h = spliced
		defer h.Free()
	}

	pos, err := m.positions(startPos, seqLen)
	if err != nil {
		return nil, err
	}
	defer pos.Free()

	blocks, err := m.b.Zeros([]int{0, 1, seqLen, cfg.HiddenSize}, tensor.Float32, m.s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: block init: %w", err)
	}
	defer blocks.Free()

	h, blocks, err = m.runDecoder(h, blocks, pos, seqLen, startPos, cache)
	if err != nil {
		return nil, err
	}
	defer h.Free()
	defer blocks.Free()

	if cache != nil {
		if err := m.trimLocalSlots(cache, seqLen > 1); err != nil {
			return nil, err
		}
	}
	if !needLogits {
		if err := cache.FlushPending(); err != nil {
			return nil, fmt.Errorf("inkling2: flush kv cache: %w", err)
		}
		return nil, nil
	}

	logits, err := m.logitsFromHidden(h, blocks, seqLen, cache)
	if err != nil {
		return nil, err
	}
	defer logits.Free()

	capped, err := m.o.softcap(logits, float32(cfg.FinalLogitSoftcapping))
	if err != nil {
		return nil, err
	}
	defer capped.Free()

	// The checkpoint pads the vocabulary; the reference truncates the logits
	// to the unpadded size.
	out, err := capped.Float32Data()
	if err != nil {
		return nil, err
	}
	if n := cfg.UnpaddedVocabSize; n > 0 && n < len(out) {
		out = out[:n]
	}

	// The cache queued this pass's K/V and conv-state updates instead of
	// dispatching them one by one; send them now. Without this they stay
	// lazy and their graphs accumulate across decode steps.
	if cache != nil {
		if err := cache.FlushPending(); err != nil {
			return nil, fmt.Errorf("inkling2: flush kv cache: %w", err)
		}
	}
	return out, nil
}

// trimSlack is how far past its window a local slot may grow during decode
// before it is trimmed, so the copy happens once per trimSlack tokens rather
// than every token.
const trimSlack = 256

// trimLocalSlots drops the keys local-layer slots can no longer attend to.
// The next query sits at the cache's length, so window-1 keys before it are
// all any local layer will read again. Without this, 40 of the 48 slots keep
// the whole history and hold most of the cache. After a prefill the slots
// are trimmed exactly; during decode, only once they pass the slack.
func (m *Model) trimLocalSlots(cache *llm.KVCache, exact bool) error {
	keep := localWindow(true, m.cfg) - 1
	if keep <= 0 {
		return nil
	}
	limit := keep
	if !exact {
		limit += trimSlack
	}
	for _, v := range m.visits() {
		if !m.cfg.LocalLayer[v.layer] {
			continue
		}
		layer, err := cache.Get(v.slot)
		if err != nil || layer == nil || layer.K == nil {
			continue
		}
		if cache.CachedLen()-cache.Offset(v.slot) <= limit {
			continue
		}
		if err := cache.TrimFront(v.slot, keep); err != nil {
			return fmt.Errorf("inkling2: trim slot %d: %w", v.slot, err)
		}
	}
	return nil
}

// runDecoder runs the pre-loop layers, the looped core and the post-loop
// layers, returning the final hidden state and the block-snapshot stack the
// final block attention reads. h is [1, L, H]; blocks is [N, 1, L, H]. The
// caller owns both results.
func (m *Model) runDecoder(h, blocks, pos tensor.Array, seqLen, startPos int, cache *llm.KVCache) (tensor.Array, tensor.Array, error) {
	cfg := m.cfg

	var err error

	// Pre-loop layers.
	for i := 0; i < cfg.CoreStart; i++ {
		next, nb, lerr := m.runLayer(m.w.layers[i], h, blocks, nil, pos, seqLen, startPos, cache, i)
		if lerr != nil {
			return nil, nil, fmt.Errorf("inkling2: layer %d: %w", i, lerr)
		}
		h.Free()
		h = next
		if nb != nil {
			blocks.Free()
			blocks = nb
		}
	}

	// The state every core pass restarts from.
	preH := m.b.RetainArray(h)
	preBlocks := m.b.RetainArray(blocks)
	defer preH.Free()
	defer preBlocks.Free()

	coreLen := cfg.CoreEnd - cfg.CoreStart
	preludeBlocks := blocks.Shape()[0]
	prevH := preH
	prevBlocks := preBlocks
	dropPrev := func() {
		if prevH != preH {
			prevH.Free()
		}
		if prevBlocks != preBlocks {
			prevBlocks.Free()
		}
	}
	defer func() { dropPrev() }()

	for pass := 0; pass < cfg.NumPasses; pass++ {
		if pass > 0 {
			// Restart from the pre-loop state; messages come from the
			// previous pass's output.
			h.Free()
			h = m.b.RetainArray(preH)
			blocks.Free()
			blocks = m.b.RetainArray(preBlocks)
		}

		for k := 0; k < coreLen; k++ {
			layer := cfg.CoreStart + k
			var messages tensor.Array
			if pass > 0 {
				messages, err = m.messageInput(prevBlocks, prevH, k)
				if err != nil {
					return nil, nil, fmt.Errorf("inkling2: messages layer %d pass %d: %w", layer, pass, err)
				}
			}
			slot := cfg.CoreStart + pass*coreLen + k
			next, newBlocks, lerr := m.runLayer(m.w.layers[layer], h, blocks, messages, pos, seqLen, startPos, cache, slot)
			freeArr(messages)
			if lerr != nil {
				return nil, nil, fmt.Errorf("inkling2: layer %d pass %d: %w", layer, pass, lerr)
			}
			h.Free()
			h = next
			if newBlocks != nil {
				blocks.Free()
				blocks = newBlocks
			}
		}

		// This pass's output becomes the next pass's message source. The
		// bank drops the prelude blocks and the first block this pass
		// appended, so only blocks produced after the core's first boundary
		// are visible.
		if pass < cfg.NumPasses-1 {
			dropPrev()
			// Every loop layer of the next pass reads this state normalized.
			normed, nerr := m.o.unweightedRMSNorm(h, float32(cfg.RMSNormEPS), nil)
			if nerr != nil {
				prevH, prevBlocks = preH, preBlocks
				return nil, nil, fmt.Errorf("inkling2: message norm: %w", nerr)
			}
			prevH = normed
			skip := preludeBlocks + 1
			if skip > blocks.Shape()[0] {
				skip = blocks.Shape()[0]
			}
			sliced, serr := m.b.Slice(blocks,
				[]int{skip, 0, 0, 0},
				[]int{blocks.Shape()[0], blocks.Shape()[1], blocks.Shape()[2], blocks.Shape()[3]},
				[]int{1, 1, 1, 1}, m.s)
			if serr != nil {
				return nil, nil, fmt.Errorf("inkling2: message block slice: %w", serr)
			}
			prevBlocks = sliced
		}
	}

	// Post-loop layers.
	postBase := cfg.CoreStart + cfg.NumPasses*(cfg.CoreEnd-cfg.CoreStart)
	for i := cfg.CoreEnd; i < cfg.NumHiddenLayers; i++ {
		slot := postBase + i - cfg.CoreEnd
		next, nb, lerr := m.runLayer(m.w.layers[i], h, blocks, nil, pos, seqLen, startPos, cache, slot)
		if lerr != nil {
			return nil, nil, fmt.Errorf("inkling2: layer %d: %w", i, lerr)
		}
		h.Free()
		h = next
		if nb != nil {
			blocks.Free()
			blocks = nb
		}
	}

	return h, blocks, nil
}

// logitsFromHidden applies the final block attention, the final norm and the
// vocabulary head to the decoder's last hidden state, returning [1, 1, vocab]
// logits before softcapping. When cache is non-nil, the last position's
// post-block-attention hidden state is retained into the cache so an exact
// prompt-cache hit can reproduce the logits without re-running the prompt.
func (m *Model) logitsFromHidden(h, blocks tensor.Array, seqLen int, cache *llm.KVCache) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	finalNormed, err := o.unweightedRMSNorm(h, float32(cfg.RMSNormEPS), nil)
	if err != nil {
		return nil, fmt.Errorf("inkling2: final_input norm: %w", err)
	}
	defer finalNormed.Free()

	h, err = m.blockAttention(m.w.finalInputQuery, blocks, finalNormed)
	if err != nil {
		return nil, fmt.Errorf("inkling2: final_input: %w", err)
	}
	defer h.Free()

	if cache != nil {
		// The final norm and vocabulary head are all a prompt-cache hit
		// needs from here on, so the model and the cache keep this exact
		// array.
		var last tensor.Array
		if seqLen > 1 {
			last, err = m.lastPosition(h, seqLen)
			if err != nil {
				return nil, err
			}
		} else {
			last = m.b.RetainArray(h)
		}
		if m.lastHidden != nil {
			m.lastHidden.Free()
		}
		m.lastHidden = last
		cache.SetLastHidden(m.b.RetainArray(last))
	}

	h, err = o.rmsNorm(h, m.w.finalNorm, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("inkling2: final norm: %w", err)
	}
	defer h.Free()

	last, err := m.lastPosition(h, seqLen)
	if err != nil {
		return nil, err
	}
	defer last.Free()

	logits, err := m.vocabLogits(last)
	if err != nil {
		return nil, fmt.Errorf("inkling2: logits: %w", err)
	}
	return logits, nil
}

func (m *Model) positions(startPos, seqLen int) (tensor.Array, error) {
	vals := make([]float32, seqLen)
	for i := range vals {
		vals[i] = float32(startPos + i)
	}
	p, err := m.b.NewArrayFromFloat32(vals, []int{1, seqLen})
	if err != nil {
		return nil, fmt.Errorf("inkling2: positions: %w", err)
	}
	return p, nil
}

func (m *Model) lastPosition(h tensor.Array, seqLen int) (tensor.Array, error) {
	shape := h.Shape()
	start := []int{0, seqLen - 1, 0}
	stop := []int{shape[0], seqLen, shape[len(shape)-1]}
	return m.b.Slice(h, start, stop, []int{1, 1, 1}, m.s)
}

// runLayer executes one physical layer and returns the new hidden state and
// block snapshots. h is [B, L, H]; blocks is [B, L, nBlocks, H].
func (m *Model) runLayer(lw *layerWeights, h, blocks, messages, pos tensor.Array, seqLen, startPos int, cache *llm.KVCache, slot int) (tensor.Array, tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	blockResidual := h

	// Block snapshots store the normalized residual, and both block-attention
	// sites read that same normalized state.
	normedResidual, err := o.unweightedRMSNorm(blockResidual, float32(cfg.RMSNormEPS), nil)
	if err != nil {
		return nil, nil, fmt.Errorf("block residual norm: %w", err)
	}
	defer normedResidual.Free()

	// Attention input: block-residual attention, or the raw hidden state on
	// the first block boundary (layer 0), which has no attention_input.
	//
	// On full-attention layers the block attention returns three queries
	// flattened into one [B, L, 3H] tensor: one each for q, k and v.
	attnIn := h
	var attnInOwned tensor.Array
	var qSrc, kSrc, vSrc tensor.Array
	if lw.attentionInputQuery != nil {
		var err error
		attnIn, err = m.blockAttention(lw.attentionInputQuery, blocks, normedResidual)
		if err != nil {
			return nil, nil, fmt.Errorf("attention_input: %w", err)
		}
		attnInOwned = attnIn

		if lw.isLocal {
			qSrc, kSrc, vSrc = attnIn, attnIn, attnIn
		} else {
			qSrc, kSrc, vSrc, err = m.splitQueries(attnIn, seqLen)
			if err != nil {
				freeArr(attnInOwned)
				return nil, nil, err
			}
			defer qSrc.Free()
			defer kSrc.Free()
			defer vSrc.Free()
		}
	} else {
		qSrc, kSrc, vSrc = attnIn, attnIn, attnIn
	}
	defer freeArr(attnInOwned)

	// Message gating: q, k, v and mlp each read their own message slot.
	qIn, kIn, vIn := qSrc, kSrc, vSrc
	var qOwned, kOwned, vOwned tensor.Array
	if messages != nil {
		var err error
		if qIn, err = m.applyMessageGate(lw.qMessageGate, qSrc, messages, 0); err != nil {
			return nil, nil, fmt.Errorf("q message gate: %w", err)
		}
		qOwned = qIn
		defer freeArr(qOwned)
		if kIn, err = m.applyMessageGate(lw.kMessageGate, kSrc, messages, 1); err != nil {
			return nil, nil, fmt.Errorf("k message gate: %w", err)
		}
		kOwned = kIn
		defer freeArr(kOwned)
		if vIn, err = m.applyMessageGate(lw.vMessageGate, vSrc, messages, 2); err != nil {
			return nil, nil, fmt.Errorf("v message gate: %w", err)
		}
		vOwned = vIn
		defer freeArr(vOwned)
	}

	cs, err := m.loadConvStates(cache, slot)
	if err != nil {
		return nil, nil, err
	}
	// The four conv states are replaced as each conv runs; the originals are
	// released once the last one has consumed them.
	defer cs.free()

	attnOut, cs, err := m.attention(lw, qIn, kIn, vIn, pos, seqLen, startPos, cache, slot, cs)
	if err != nil {
		return nil, nil, err
	}
	defer attnOut.Free()

	// A block boundary appends its pre-attention state as a snapshot and
	// leaves the running residual alone; other layers add the attention
	// output to it, inside the conv kernel on prefill.
	boundary := cfg.isBlockBoundary(lw.index)
	postAttnState := cs.attnPost
	cs.attnPost = nil
	var residual tensor.Array
	if seqLen > 1 && !boundary {
		residual, cs.attnPost, err = m.shortConvAdd(attnOut, lw.postAttnConv, postAttnState, blockResidual, seqLen, tensor.Float32)
		freeArr(postAttnState)
		if err != nil {
			return nil, nil, fmt.Errorf("post_attention_convolution: %w", err)
		}
		defer residual.Free()
	} else {
		convOut, next, err := m.shortConv(attnOut, lw.postAttnConv, postAttnState, seqLen, nil)
		cs.attnPost = next
		freeArr(postAttnState)
		if err != nil {
			return nil, nil, fmt.Errorf("post_attention_convolution: %w", err)
		}
		defer convOut.Free()
		residual = convOut
		if !boundary {
			sum, err := m.b.Add(blockResidual, convOut, m.s)
			if err != nil {
				return nil, nil, fmt.Errorf("residual add: %w", err)
			}
			residual = sum
			defer sum.Free()
		}
	}
	var newBlocks tensor.Array
	if boundary {
		newBlocks, err = m.appendBlock(blocks, normedResidual)
		if err != nil {
			return nil, nil, err
		}
	}

	mlpBlocks := blocks
	if newBlocks != nil {
		mlpBlocks = newBlocks
	}

	mlpNorm, err := o.unweightedRMSNorm(residual, float32(cfg.RMSNormEPS), nil)
	if err != nil {
		freeArr(newBlocks)
		return nil, nil, fmt.Errorf("mlp input norm: %w", err)
	}
	defer mlpNorm.Free()

	mlpIn, err := m.blockAttention(lw.mlpInputQuery, mlpBlocks, mlpNorm)

	if err != nil {
		freeArr(newBlocks)
		return nil, nil, fmt.Errorf("mlp_input: %w", err)
	}
	defer mlpIn.Free()

	if messages != nil {
		gated, err := m.applyMessageGate(lw.mlpMessageGate, mlpIn, messages, 3)
		if err != nil {
			freeArr(newBlocks)
			return nil, nil, fmt.Errorf("mlp message gate: %w", err)
		}
		defer gated.Free()
		mlpIn = gated
	}

	normed, err := o.rmsNorm(mlpIn, lw.postAttnNorm, float32(cfg.RMSNormEPS))
	if err != nil {
		freeArr(newBlocks)
		return nil, nil, fmt.Errorf("post_attention_layernorm: %w", err)
	}
	defer normed.Free()

	mlpOut, err := m.moe(lw.mlp, normed)
	if err != nil {
		freeArr(newBlocks)
		return nil, nil, err
	}
	defer mlpOut.Free()

	// The reference returns each layer's state in the model dtype, so the
	// inter-layer residual stream is bf16, not fp32.
	postMLPState := cs.mlpPost
	cs.mlpPost = nil
	var out tensor.Array
	if seqLen > 1 {
		out, cs.mlpPost, err = m.shortConvAdd(mlpOut, lw.postMLPConv, postMLPState, residual, seqLen, m.dtype)
		freeArr(postMLPState)
		if err != nil {
			freeArr(newBlocks)
			return nil, nil, fmt.Errorf("post_mlp_convolution: %w", err)
		}
	} else {
		conv, next, err := m.shortConv(mlpOut, lw.postMLPConv, postMLPState, seqLen, nil)
		cs.mlpPost = next
		freeArr(postMLPState)
		if err != nil {
			freeArr(newBlocks)
			return nil, nil, fmt.Errorf("post_mlp_convolution: %w", err)
		}
		defer conv.Free()
		if out, err = m.b.Add(residual, conv, m.s); err != nil {
			freeArr(newBlocks)
			return nil, nil, fmt.Errorf("mlp residual add: %w", err)
		}
	}
	if m.dtype != tensor.Float32 && out.Dtype() != m.dtype {
		cast, cerr := m.b.AsType(out, m.dtype, m.s)
		out.Free()
		if cerr != nil {
			freeArr(newBlocks)
			return nil, nil, fmt.Errorf("layer dtype cast: %w", cerr)
		}
		out = cast
	}
	if err := m.storeConvStates(cache, slot, cs, seqLen > 1); err != nil {
		out.Free()
		freeArr(newBlocks)
		return nil, nil, err
	}
	return out, newBlocks, nil
}

// splitQueries divides a [B, L, 3*H] block-attention output into its three
// [B, L, H] query streams (q, k, v).
func (m *Model) splitQueries(x tensor.Array, seqLen int) (tensor.Array, tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	hidden := shape[len(shape)-1] / 3
	if hidden*3 != shape[len(shape)-1] {
		return nil, nil, nil, fmt.Errorf("splitQueries: last dim %d is not a multiple of 3", shape[len(shape)-1])
	}

	parts := make([]tensor.Array, 3)
	for i := 0; i < 3; i++ {
		start := []int{0, 0, i * hidden}
		stop := []int{shape[0], seqLen, (i + 1) * hidden}
		p, err := m.b.Slice(x, start, stop, []int{1, 1, 1}, m.s)
		if err != nil {
			for _, q := range parts[:i] {
				q.Free()
			}
			return nil, nil, nil, fmt.Errorf("splitQueries %d: %w", i, err)
		}
		parts[i] = p
	}
	return parts[0], parts[1], parts[2], nil
}

// appendBlock pushes the normalized residual onto the block stack. The stack
// is [N, B, L, H] with the block axis first, matching the reference.
func (m *Model) appendBlock(blocks, h tensor.Array) (tensor.Array, error) {
	shape := h.Shape()
	exp, err := m.b.Reshape(h, []int{1, shape[0], shape[1], shape[len(shape)-1]}, m.s)
	if err != nil {
		return nil, fmt.Errorf("block reshape: %w", err)
	}
	defer exp.Free()
	out, err := m.b.ConcatenateAxis([]tensor.Array{blocks, exp}, 0, m.s)
	if err != nil {
		return nil, fmt.Errorf("block append: %w", err)
	}
	return out, nil
}
