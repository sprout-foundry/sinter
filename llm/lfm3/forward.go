//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// ForwardPrefill runs the forward pass over a full sequence of tokens.
func (m *Model) ForwardPrefill(ids tensor.Array, seqLen int, cache *llm.KVCache) ([]float32, error) {
	return m.prefill(ids, seqLen, 0, cache)
}

// ForwardPrefillFrom runs the model over a delta that extends a populated
// cache; startPos is the absolute position of ids[0].
func (m *Model) ForwardPrefillFrom(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) ([]float32, error) {
	return m.prefill(ids, seqLen, startPos, cache)
}

func (m *Model) prefill(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) ([]float32, error) {
	logits, err := m.forward(ids, seqLen, startPos, cache)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	return m.toFloat32(logits)
}

// toFloat32 reads an array as float32, casting when the model runs in a
// lower precision dtype.
func (m *Model) toFloat32(a tensor.Array) ([]float32, error) {
	if a.Dtype() == tensor.Float32 {
		return a.Float32Data()
	}
	f, err := m.backend.AsType(a, tensor.Float32, m.stream)
	if err != nil {
		return nil, err
	}
	defer f.Free()
	return f.Float32Data()
}

// ForwardDecode runs the model for a single token at absolute position pos.
func (m *Model) ForwardDecode(tokenID int, pos int, cache *llm.KVCache) ([]float32, error) {
	logits, err := m.decode(tokenID, pos, cache)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	return m.toFloat32(logits)
}

// ForwardDecodeArgmax samples greedily on the GPU, skipping the full
// [vocab] readback.
func (m *Model) ForwardDecodeArgmax(tokenID int, pos int, cache *llm.KVCache) (int, error) {
	logits, err := m.decode(tokenID, pos, cache)
	if err != nil {
		return 0, err
	}
	defer logits.Free()
	idx, err := m.backend.ArgMax(logits, false, m.stream)
	if err != nil {
		return 0, err
	}
	defer idx.Free()
	data, err := idx.Uint32Data()
	if err != nil {
		return 0, err
	}
	if len(data) == 0 {
		return 0, fmt.Errorf("lfm3: argmax returned nothing")
	}
	return int(data[0]), nil
}

func (m *Model) decode(tokenID, pos int, cache *llm.KVCache) (tensor.Array, error) {
	ids, err := m.backend.NewArrayFromInt64([]int64{int64(tokenID)}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	defer ids.Free()
	logits, err := m.forward(ids, 1, pos, cache)
	if err != nil {
		return nil, err
	}
	// forward returns the last position's logits; a single-token call is
	// already that, so the extra slice forward applies is a no-op view.
	return logits, nil
}

// ForwardDecodeArgmaxArray is the array-in/array-out form of
// ForwardDecodeArgmax. It reads the token back rather than chaining
// lazily; the engine's compiled-decode loop takes over after the first
// step, so this only has to satisfy the interface contract.
func (m *Model) ForwardDecodeArgmaxArray(tokenArr tensor.Array, pos int, cache *llm.KVCache) (tensor.Array, error) {
	data, err := tokenArr.Int64Data()
	if err != nil {
		return nil, fmt.Errorf("lfm3: read token array: %w", err)
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("lfm3: empty token array")
	}
	next, err := m.ForwardDecodeArgmax(int(data[0]), pos, cache)
	if err != nil {
		return nil, err
	}
	arr, err := m.backend.NewArrayFromInt64([]int64{int64(next)}, []int{1, 1})
	if err != nil {
		return nil, err
	}
	if err := arr.AsyncEval(); err != nil {
		arr.Free()
		return nil, err
	}
	return arr, nil
}

// forward runs the embedding lookup and every layer, returning logits for
// the last position.
func (m *Model) forward(ids tensor.Array, seqLen, startPos int, cache *llm.KVCache) (tensor.Array, error) {
	h, err := m.embed(ids, seqLen)
	if err != nil {
		return nil, err
	}
	defer h.Free()

	for i := 0; i < m.cfg.NumLayers; i++ {
		out, err := m.forwardLayer(h, i, seqLen, startPos, cache)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		h.Free()
		h = out
	}
	if cache != nil {
		if err := cache.FlushPending(); err != nil {
			return nil, fmt.Errorf("flush kv cache: %w", err)
		}
	}

	normed, err := m.rmsNorm(h, m.w.embeddingNorm)
	if err != nil {
		return nil, fmt.Errorf("final norm: %w", err)
	}
	defer normed.Free()
	logits, err := m.w.embed.Logits(normed, m.backend, m.stream)
	if err != nil {
		return nil, err
	}
	if seqLen == 1 {
		if cache != nil {
			cache.SetLastHidden(m.backend.RetainArray(normed))
		}
		return logits, nil
	}
	defer logits.Free()
	last, err := m.backend.Slice(logits, []int{0, seqLen - 1, 0}, []int{1, seqLen, m.cfg.VocabSize}, []int{1, 1, 1}, m.stream)
	if err != nil {
		return nil, fmt.Errorf("slice last logits: %w", err)
	}
	if cache != nil {
		hid, err := m.backend.Slice(normed, []int{0, seqLen - 1, 0}, []int{1, seqLen, m.cfg.HiddenSize}, []int{1, 1, 1}, m.stream)
		if err != nil {
			last.Free()
			return nil, fmt.Errorf("slice last hidden: %w", err)
		}
		cache.SetLastHidden(hid)
	}
	return last, nil
}

// embed looks up token embeddings and replaces the image spans with their
// vision features. Returns [1, seqLen, hidden].
func (m *Model) embed(ids tensor.Array, seqLen int) (tensor.Array, error) {
	lookup, err := m.w.embed.Lookup(ids, m.backend, m.stream)
	if err != nil {
		return nil, fmt.Errorf("embedding: %w", err)
	}
	defer lookup.Free()
	h, err := m.backend.SqueezeAxis(lookup, 2, m.stream)
	if err != nil {
		return nil, fmt.Errorf("squeeze: %w", err)
	}
	defer h.Free()
	if len(m.imgSpans) == 0 {
		return m.backend.RetainArray(h), nil
	}
	return m.spliceImages(h, seqLen)
}

func (m *Model) forwardLayer(h tensor.Array, i, seqLen, startPos int, cache *llm.KVCache) (tensor.Array, error) {
	lw := &m.w.layers[i]
	s := m.stream

	normed, err := m.rmsNorm(h, lw.operatorNorm)
	if err != nil {
		return nil, fmt.Errorf("operator norm: %w", err)
	}
	defer normed.Free()

	var block tensor.Array
	if m.cfg.LayerTypes[i] == "conv" {
		block, err = m.shortConv(normed, lw, i, seqLen, cache)
	} else {
		block, err = m.attention(normed, lw, i, seqLen, startPos, cache)
	}
	if err != nil {
		return nil, err
	}
	defer block.Free()

	if lw.postOperatorNorm != nil {
		block, err = m.rmsNorm(block, lw.postOperatorNorm)
		if err != nil {
			return nil, fmt.Errorf("post operator norm: %w", err)
		}
		defer block.Free()
	}
	residual, err := m.backend.Add(h, block, s)
	if err != nil {
		return nil, fmt.Errorf("residual: %w", err)
	}
	defer residual.Free()

	ffNormed, err := m.rmsNorm(residual, lw.ffnNorm)
	if err != nil {
		return nil, fmt.Errorf("ffn norm: %w", err)
	}
	defer ffNormed.Free()
	ffOut, err := m.mlp(ffNormed, lw)
	if err != nil {
		return nil, fmt.Errorf("mlp: %w", err)
	}
	defer ffOut.Free()

	if lw.postFfnNorm != nil {
		ffOut, err = m.rmsNorm(ffOut, lw.postFfnNorm)
		if err != nil {
			return nil, fmt.Errorf("post ffn norm: %w", err)
		}
		defer ffOut.Free()
	}
	return m.backend.Add(residual, ffOut, s)
}

// attention runs one grouped-query attention layer:
//
//	q = q_norm(q_proj(x)); k = k_norm(k_proj(x)); v = v_proj(x)
//	q, k = rope(q, k) with the layer type's table
//	out = sdpa(q, cache‖k, cache‖v)
//	out = out * sigmoid(gate_proj(x)) per head;  o_proj(out)
func (m *Model) attention(x tensor.Array, lw *layerWeights, layerIdx, seqLen, startPos int, cache *llm.KVCache) (tensor.Array, error) {
	s, b, cfg := m.stream, m.backend, m.cfg
	hd := m.cfg.HeadDim

	q2d, err := lw.qProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("q proj: %w", err)
	}
	defer q2d.Free()
	k2d, err := lw.kProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("k proj: %w", err)
	}
	defer k2d.Free()
	v2d, err := lw.vProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("v proj: %w", err)
	}
	defer v2d.Free()

	qR, err := b.Reshape(q2d, []int{1, seqLen, cfg.NumHeads, hd}, s)
	if err != nil {
		return nil, err
	}
	qN, err := llm.RMSNorm(qR, lw.qNorm, cfg.RMSNormEPS, b, s)
	qR.Free()
	if err != nil {
		return nil, fmt.Errorf("q norm: %w", err)
	}
	defer qN.Free()
	kR, err := b.Reshape(k2d, []int{1, seqLen, cfg.NumKVHeads, hd}, s)
	if err != nil {
		return nil, err
	}
	kN, err := llm.RMSNorm(kR, lw.kNorm, cfg.RMSNormEPS, b, s)
	kR.Free()
	if err != nil {
		return nil, fmt.Errorf("k norm: %w", err)
	}
	defer kN.Free()
	vR, err := b.Reshape(v2d, []int{1, seqLen, cfg.NumKVHeads, hd}, s)
	if err != nil {
		return nil, err
	}
	defer vR.Free()

	// [B, T, H, D] -> [B, H, T, D]
	qT, err := b.TransposeAxes(qN, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer qT.Free()
	kT, err := b.TransposeAxes(kN, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer kT.Free()
	vT, err := b.TransposeAxes(vR, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer vT.Free()

	table := m.ropeFull
	if cfg.LayerTypes[layerIdx] == "sliding_attention" {
		table = m.ropeSlide
	}
	qRot, err := b.FastRoPE(qT, hd, false, 0, 1.0, startPos, table, s)
	if err != nil {
		return nil, fmt.Errorf("q rope: %w", err)
	}
	defer qRot.Free()
	kRot, err := b.FastRoPE(kT, hd, false, 0, 1.0, startPos, table, s)
	if err != nil {
		return nil, fmt.Errorf("k rope: %w", err)
	}
	defer kRot.Free()

	kForAttn, vForAttn, err := m.cacheKV(layerIdx, kRot, vT, cache)
	if err != nil {
		return nil, err
	}
	defer kForAttn.Free()
	defer vForAttn.Free()

	ctx, err := m.attend(qRot, kForAttn, vForAttn, layerIdx, seqLen, startPos, cache)
	if err != nil {
		return nil, err
	}
	defer ctx.Free()

	// [B, H, T, D] -> [B, T, H*D]
	ctxT, err := b.TransposeAxes(ctx, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer ctxT.Free()
	if lw.gateProj != nil {
		g, err := lw.gateProj.Forward(x, b, s)
		if err != nil {
			return nil, fmt.Errorf("gate proj: %w", err)
		}
		defer g.Free()
		gs, err := b.Sigmoid(g, s)
		if err != nil {
			return nil, fmt.Errorf("gate sigmoid: %w", err)
		}
		defer gs.Free()
		gate, err := b.Reshape(gs, []int{1, seqLen, cfg.NumHeads, 1}, s)
		if err != nil {
			return nil, err
		}
		defer gate.Free()
		ctxT, err = b.Multiply(ctxT, gate, s)
		if err != nil {
			return nil, fmt.Errorf("gate multiply: %w", err)
		}
		defer ctxT.Free()
	}
	ctxFlat, err := b.Reshape(ctxT, []int{1, seqLen, cfg.NumHeads * hd}, s)
	if err != nil {
		return nil, err
	}
	defer ctxFlat.Free()
	return lw.oProj.Forward(ctxFlat, b, s)
}

// cacheKV appends this step's K/V to the cache and returns the views to
// attend over (caller-owned).
// cacheKV records this step's keys and values and returns the arrays to
// attend over. The first write stores the prefill; later ones append into
// the grown buffer. AppendWindow consumes what it is given, hence the
// retains — k and v are owned by the caller.
func (m *Model) cacheKV(layerIdx int, k, v tensor.Array, cache *llm.KVCache) (tensor.Array, tensor.Array, error) {
	if cache == nil {
		return m.backend.RetainArray(k), m.backend.RetainArray(v), nil
	}
	if !cache.IsInitialized(layerIdx) {
		if err := cache.Store(layerIdx, m.backend.RetainArray(k), m.backend.RetainArray(v)); err != nil {
			return nil, nil, err
		}
		return m.backend.RetainArray(k), m.backend.RetainArray(v), nil
	}
	return cache.AppendWindow(layerIdx, m.backend.RetainArray(k), m.backend.RetainArray(v))
}

// attend runs the attention for one layer with its window. Sliding layers
// see only the trailing window of keys: a decode step slices K/V to that
// window and attends unmasked; a prefill drops the keys no query can reach
// and masks the rest with a band. Full layers see everything.
func (m *Model) attend(q, k, v tensor.Array, layerIdx, seqLen, startPos int, cache *llm.KVCache) (tensor.Array, error) {
	s, b := m.stream, m.backend
	scale := float32(1.0 / math.Sqrt(float64(m.cfg.HeadDim)))
	window := 0
	if m.cfg.LayerTypes[layerIdx] == "sliding_attention" {
		window = m.cfg.SlidingWindow
	}
	maskMode, maskArr := "", tensor.Array(nil)
	defer func() {
		if maskArr != nil {
			maskArr.Free()
		}
	}()
	kvLen := k.Shape()[2]
	switch {
	case window > 0 && kvLen > window && seqLen == 1:
		sl, err := m.sliceKV(k, v, kvLen-window)
		if err != nil {
			return nil, err
		}
		defer sl.k.Free()
		defer sl.v.Free()
		k, v = sl.k, sl.v
	case window > 0 && seqLen > 1:
		// Query i (absolute startPos+i) reaches keys in
		// [startPos+i-window+1, startPos+i]. Drop the unreachable head,
		// then band-mask the remainder unless the window already covers it.
		lo := 0
		if startPos > window-1 {
			lo = startPos - window + 1
		}
		if lo > 0 {
			sl, err := m.sliceKV(k, v, lo)
			if err != nil {
				return nil, err
			}
			defer sl.k.Free()
			defer sl.v.Free()
			k, v = sl.k, sl.v
			kvLen -= lo
		}
		if kvLen > window {
			var err error
			maskArr, err = m.bandMask(q.Dtype(), seqLen, kvLen, startPos, window, lo)
			if err != nil {
				return nil, err
			}
			maskMode = "array"
		} else {
			maskMode = "causal"
		}
	case seqLen > 1:
		maskMode = "causal"
	}
	ctx, err := b.FastScaledDotProductAttention(q, k, v, scale, maskMode, maskArr, nil, s)
	if err != nil {
		return nil, fmt.Errorf("attention: %w", err)
	}
	return ctx, nil
}

// bandMask builds the additive sliding-window causal mask for a prefill on
// a local layer: [1,1,qLen,kvLen], 0 where key j is visible to query i and
// -inf elsewhere. Query i sits at absolute position startPos+i; key j sits
// at kvBase+j. It is cast to dtype so SDPA's additive-mask promotion
// matches q/k/v.
func (m *Model) bandMask(dtype tensor.Dtype, qLen, kvLen, startPos, window, kvBase int) (tensor.Array, error) {
	s, b := m.stream, m.backend
	mask := make([]float32, qLen*kvLen)
	for i := 0; i < qLen; i++ {
		qPos := startPos + i
		for j := 0; j < kvLen; j++ {
			kPos := kvBase + j
			if kPos > qPos || qPos-kPos >= window {
				mask[i*kvLen+j] = float32(math.Inf(-1))
			}
		}
	}
	arr, err := b.NewArrayFromFloat32(mask, []int{1, 1, qLen, kvLen})
	if err != nil {
		return nil, err
	}
	defer arr.Free()
	return b.AsType(arr, dtype, s)
}

type kvPair struct{ k, v tensor.Array }

func (m *Model) sliceKV(k, v tensor.Array, from int) (kvPair, error) {
	s := m.stream
	slice := func(a tensor.Array) (tensor.Array, error) {
		shape := a.Shape()
		return m.backend.Slice(a, []int{0, 0, from, 0}, []int{shape[0], shape[1], shape[2], shape[3]}, []int{1, 1, 1, 1}, s)
	}
	ks, err := slice(k)
	if err != nil {
		return kvPair{}, fmt.Errorf("window slice K: %w", err)
	}
	vs, err := slice(v)
	if err != nil {
		ks.Free()
		return kvPair{}, fmt.Errorf("window slice V: %w", err)
	}
	return kvPair{ks, vs}, nil
}

// shortConv runs the gated depthwise convolution layer:
//
//	B, C, x = in_proj(x);  u = B * x
//	conv = depthwise_conv1d(state ‖ u, kernel)   (state: the last kernel-1
//	                                       inputs, zero at the sequence start)
//	out = out_proj(C * conv)
func (m *Model) shortConv(x tensor.Array, lw *layerWeights, layerIdx, seqLen int, cache *llm.KVCache) (tensor.Array, error) {
	s, b := m.stream, m.backend
	hidden := m.cfg.HiddenSize
	kernel := m.cfg.ConvLCache

	bcx, err := lw.inProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("in_proj: %w", err)
	}
	defer bcx.Free()

	bSlice, err := b.Slice(bcx, []int{0, 0, 0}, []int{1, seqLen, hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, fmt.Errorf("slice B: %w", err)
	}
	defer bSlice.Free()
	cSlice, err := b.Slice(bcx, []int{0, 0, hidden}, []int{1, seqLen, 2 * hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, fmt.Errorf("slice C: %w", err)
	}
	defer cSlice.Free()
	xSlice, err := b.Slice(bcx, []int{0, 0, 2 * hidden}, []int{1, seqLen, 3 * hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, fmt.Errorf("slice x: %w", err)
	}
	defer xSlice.Free()

	u, err := b.Multiply(bSlice, xSlice, s)
	if err != nil {
		return nil, fmt.Errorf("B*x: %w", err)
	}
	defer u.Free()

	// The conv sees [state ‖ u]; on prefill without state it is left-padded
	// with zeros instead. The new state is the last kernel-1 rows.
	var convInput tensor.Array
	var state tensor.Array
	if cache != nil {
		_, state, _ = cache.GetState(layerIdx)
	}
	if state != nil {
		convInput, err = b.ConcatenateAxis([]tensor.Array{state, u}, 1, s)
	} else {
		zeros, err := b.Zeros([]int{1, kernel - 1, hidden}, u.Dtype(), s)
		if err != nil {
			return nil, fmt.Errorf("zeros: %w", err)
		}
		convInput, err = b.ConcatenateAxis([]tensor.Array{zeros, u}, 1, s)
		zeros.Free()
	}
	if err != nil {
		return nil, fmt.Errorf("concat conv input: %w", err)
	}
	defer convInput.Free()

	if cache != nil {
		shape := convInput.Shape()
		newState, err := b.Slice(convInput, []int{0, shape[1] - (kernel - 1), 0}, []int{1, shape[1], hidden}, []int{1, 1, 1}, s)
		if err != nil {
			return nil, fmt.Errorf("slice conv state: %w", err)
		}
		if err := cache.StoreState(layerIdx, nil, b.RetainArray(newState)); err != nil {
			newState.Free()
			return nil, fmt.Errorf("store conv state: %w", err)
		}
		newState.Free()
	}

	// Depthwise conv: input [B, L, C], weight [C, k, 1], padding 0 because
	// convInput is already left-padded.
	convOut, err := b.Conv1D(convInput, lw.convWeight, 1, 0, 1, hidden, s)
	if err != nil {
		return nil, fmt.Errorf("conv1d: %w", err)
	}
	defer convOut.Free()
	// Keep only this step's rows.
	convOutShape := convOut.Shape()
	if convOutShape[1] > seqLen {
		convOut, err = b.Slice(convOut, []int{0, convOutShape[1] - seqLen, 0}, []int{1, convOutShape[1], hidden}, []int{1, 1, 1}, s)
		if err != nil {
			return nil, fmt.Errorf("slice conv out: %w", err)
		}
		defer convOut.Free()
	}

	y, err := b.Multiply(cSlice, convOut, s)
	if err != nil {
		return nil, fmt.Errorf("C*conv: %w", err)
	}
	defer y.Free()
	return lw.outProj.Forward(y, b, s)
}

func (m *Model) mlp(x tensor.Array, lw *layerWeights) (tensor.Array, error) {
	s, b := m.stream, m.backend
	gate, err := lw.w1.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("ff w1: %w", err)
	}
	defer gate.Free()
	up, err := lw.w3.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("ff w3: %w", err)
	}
	defer up.Free()
	gated, err := llm.SwiGLU(up, gate, b, s)
	if err != nil {
		return nil, fmt.Errorf("swiglu: %w", err)
	}
	defer gated.Free()
	return lw.w2.Forward(gated, b, s)
}
