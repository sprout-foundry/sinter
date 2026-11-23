//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// attention runs one layer's self-attention.
//
// qIn, kIn and vIn are [B, L, H] inputs to the projections (they differ only
// when message gates are active). Returns [B, L, H].
// attention runs one layer's self-attention and returns the output together
// with the updated convolution states for the cache.
func (m *Model) attention(lw *layerWeights, qIn, kIn, vIn, pos tensor.Array, seqLen, startPos int, cache *llm.KVCache, slot int, cs *convStates) (tensor.Array, *convStates, error) {
	cfg := m.cfg
	o := m.o
	a := lw.attn

	// Input norms. Local layers share one norm for q, k and v; full layers
	// have three.
	normed := func(x tensor.Array, w tensor.Array) (tensor.Array, error) {
		if w == nil {
			w = lw.inputNorm
		}
		return o.rmsNorm(x, w, float32(cfg.RMSNormEPS))
	}

	qNormed, err := normed(qIn, lw.qInputNorm)
	if err != nil {
		return nil, nil, fmt.Errorf("q norm: %w", err)
	}
	defer qNormed.Free()

	kNormed, err := normed(kIn, lw.kInputNorm)
	if err != nil {
		return nil, nil, fmt.Errorf("k norm: %w", err)
	}
	defer kNormed.Free()

	vNormed, err := normed(vIn, lw.vInputNorm)
	if err != nil {
		return nil, nil, fmt.Errorf("v norm: %w", err)
	}
	defer vNormed.Free()

	// Projections.
	q, err := a.qProj.Forward(qNormed, m.b, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("q_proj: %w", err)
	}
	defer q.Free()

	k, err := a.kProj.Forward(kNormed, m.b, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("k_proj: %w", err)
	}
	defer k.Free()

	v, err := a.vProj.Forward(vNormed, m.b, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("v_proj: %w", err)
	}
	defer v.Free()

	// Q: per-head learned scale, L2 clip, and log scaling on full layers.
	q, err = m.scaleQ(q, a, lw, pos, seqLen)
	if err != nil {
		return nil, nil, err
	}
	defer q.Free()

	// K and V pass through their short convolutions before the head split.
	// Their trailing input rows are carried in the cache so a decode step
	// sees the same window a full prefill would.
	// The returned states replace the ones loaded from the cache; cs owns
	// them from here so runLayer can write them back.
	prevKState := cs.kvKey
	k, cs.kvKey, err = m.keyValueConv(k, a.kConv, kNormed, prevKState, lw, seqLen)
	freeArr(prevKState)
	if err != nil {
		return nil, nil, fmt.Errorf("k_sconv: %w", err)
	}
	defer k.Free()

	prevVState := cs.kvValue
	v, cs.kvValue, err = m.keyValueConv(v, a.vConv, vNormed, prevVState, lw, seqLen)
	freeArr(prevVState)
	if err != nil {
		return nil, nil, fmt.Errorf("v_sconv: %w", err)
	}
	defer v.Free()

	// Split heads: [B, L, heads*headDim] -> [B, heads, L, headDim].
	q, err = toHeads(q, a.numHeads, a.headDim, m)
	if err != nil {
		return nil, nil, fmt.Errorf("q heads: %w", err)
	}
	defer q.Free()

	k, err = toHeads(k, a.numKVHeads, a.headDim, m)
	if err != nil {
		return nil, nil, fmt.Errorf("k heads: %w", err)
	}
	defer k.Free()

	vHeads, err := toHeads(v, a.numKVHeads, a.headDim, m)
	if err != nil {
		return nil, nil, fmt.Errorf("v heads: %w", err)
	}
	defer vHeads.Free()

	// K is L2-clipped after the head split.
	k, err = o.l2Clip(k, float32(cfg.QKL2ClipThreshold))
	if err != nil {
		return nil, nil, fmt.Errorf("k l2 clip: %w", err)
	}
	defer k.Free()

	// V is unweighted-RMS-normalized after the head split.
	vNormed2, err := o.unweightedRMSNorm(vHeads, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, nil, fmt.Errorf("v norm: %w", err)
	}
	defer vNormed2.Free()

	// Cache the clipped K and normalized V, then attend over the whole
	// cached prefix. On prefill this stores the prompt; on decode it appends
	// one position, so each token costs one projection rather than a full
	// re-run of the sequence.
	kAttn, vAttn := k, vNormed2
	if cache != nil {
		if cache.IsInitialized(slot) {
			kw, vw, cerr := cache.AppendWindow(slot, m.b.RetainArray(k), m.b.RetainArray(vNormed2))
			if cerr != nil {
				return nil, nil, fmt.Errorf("kv append: %w", cerr)
			}
			defer kw.Free()
			defer vw.Free()
			kAttn, vAttn = kw, vw
		} else {
			kRetained := m.b.RetainArray(k)
			vRetained := m.b.RetainArray(vNormed2)
			if cerr := cache.Store(slot, kRetained, vRetained); cerr != nil {
				kRetained.Free()
				vRetained.Free()
				return nil, nil, fmt.Errorf("kv store: %w", cerr)
			}
		}
	}

	// Learned relative-position bias, [B, heads, L, L].
	// Take the key length from the arrays actually being attended over, so
	// a sliding-window cache that returns a shorter window still lines up.
	kvLen := kAttn.Shape()[2]
	bias, err := m.relativeBias(a, lw, qNormed, pos, seqLen, kvLen, startPos)
	if err != nil {
		return nil, nil, fmt.Errorf("relative bias: %w", err)
	}
	defer bias.Free()

	// Attention sink: one extra zero logit per query.
	sinks, err := a.sink.Forward(qNormed, m.b, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("sink_proj: %w", err)
	}
	defer sinks.Free()
	sinks, err = m.reshapeSinks(sinks, a.numHeads, seqLen)
	if err != nil {
		return nil, nil, err
	}
	defer sinks.Free()

	ctx, err := m.attend(q, kAttn, vAttn, bias, sinks, lw.isLocal, seqLen, kvLen)
	if err != nil {
		return nil, nil, err
	}
	defer ctx.Free()

	// [B, heads, L, headDim] -> [B, L, heads*headDim].
	merged, err := m.b.TransposeAxes(ctx, []int{0, 2, 1, 3}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("attn transpose: %w", err)
	}
	defer merged.Free()
	merged, err = m.b.Reshape(merged, []int{1, seqLen, a.numHeads * a.headDim}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("attn reshape: %w", err)
	}
	defer merged.Free()

	// Output gate: sigmoid(gate_proj(x)) * attn, then o_proj.
	gate, err := a.gate.Forward(qNormed, m.b, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("gate_proj: %w", err)
	}
	defer gate.Free()

	gate, err = m.b.Sigmoid(gate, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("gate sigmoid: %w", err)
	}
	defer gate.Free()

	gated, err := m.b.Multiply(merged, gate, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("gate multiply: %w", err)
	}
	defer gated.Free()

	out, err := a.oProj.Forward(gated, m.b, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("o_proj: %w", err)
	}
	return out, cs, nil
}

// scaleQ applies the per-head learned scale, the L2 clip, and (full layers
// only) log scaling. q is [B, L, heads*headDim].
func (m *Model) scaleQ(q tensor.Array, a *attnWeights, lw *layerWeights, pos tensor.Array, seqLen int) (tensor.Array, error) {
	o := m.o
	shape := q.Shape()
	heads := a.numHeads
	headDim := a.headDim

	// Per-head scale is [heads, headDim]; broadcast over [B, L, heads, headDim].
	qh, err := m.b.Reshape(q, []int{shape[0], shape[1], heads, headDim}, m.s)
	if err != nil {
		return nil, fmt.Errorf("q reshape: %w", err)
	}
	defer qh.Free()

	scaled, err := m.b.Multiply(qh, a.qScale, m.s)
	if err != nil {
		return nil, fmt.Errorf("q scale: %w", err)
	}
	defer scaled.Free()

	clipped, err := o.l2Clip(scaled, float32(m.cfg.QKL2ClipThreshold))
	if err != nil {
		return nil, fmt.Errorf("q l2 clip: %w", err)
	}
	defer clipped.Free()

	out := clipped
	if !lw.isLocal {
		// Log scaling applies to full-attention layers only.
		ls, err := o.logScale(clipped, pos, m.cfg.LogScalingAlpha, m.cfg.LogScalingNFloor)
		if err != nil {
			return nil, fmt.Errorf("q log scale: %w", err)
		}
		out = ls
	}

	flat, err := m.b.Reshape(out, []int{shape[0], shape[1], heads * headDim}, m.s)
	if err != nil {
		if out != clipped {
			out.Free()
		}
		return nil, fmt.Errorf("q flatten: %w", err)
	}
	if out != clipped {
		out.Free()
	}
	return flat, nil
}

// keyValueConv applies a layer's K or V short convolution. Local layers use
// a static depthwise conv; full layers mix a static bank with per-token taps.
func (m *Model) keyValueConv(x tensor.Array, c *shortConvWeights, dynamicIn, state tensor.Array, lw *layerWeights, seqLen int) (tensor.Array, tensor.Array, error) {
	if c.dynamicProj == nil {
		return m.shortConv(x, c.static, state, seqLen)
	}
	return m.dynamicConv(x, c, dynamicIn, state, lw, seqLen)
}

// depthwiseConv applies a [channels, kernel, 1] causal depthwise conv and
// adds the residual, scaled by 1/sqrt(kernel+1).

// causalConv1D runs a depthwise conv with left padding of kernel-1 and
// truncates to the input length.

// dynamicConv applies the full-attention K/V conv: taps are the static bank
// plus per-token weights projected from the layer input, shared per KV head.
func (m *Model) dynamicConv(x tensor.Array, c *shortConvWeights, dynamicIn, state tensor.Array, lw *layerWeights, seqLen int) (tensor.Array, tensor.Array, error) {
	numHeads := lw.attn.numKVHeads
	headDim := lw.attn.headDim
	kernel := c.static.Shape()[0]
	channels := numHeads * headDim

	// Per-token taps: [B, L, numHeads*kernel] -> [B, L, numHeads, 1, kernel].
	dyn, err := c.dynamicProj.Forward(dynamicIn, m.b, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("dynamic conv proj: %w", err)
	}
	defer dyn.Free()

	dyn, err = m.b.Reshape(dyn, []int{1, seqLen, numHeads, 1, kernel}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("dynamic conv reshape: %w", err)
	}
	defer dyn.Free()

	// Static bank: [kernel, channels] -> [numHeads, headDim, kernel].
	static, err := m.b.TransposeAxes(c.static, []int{1, 0}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("static transpose: %w", err)
	}
	defer static.Free()
	static, err = m.b.Reshape(static, []int{numHeads, headDim, kernel}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("static reshape: %w", err)
	}
	defer static.Free()

	static, err = m.b.Reshape(static, []int{1, 1, numHeads, headDim, kernel}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("static broadcast: %w", err)
	}
	defer static.Free()

	weights, err := m.b.Add(static, dyn, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv weights: %w", err)
	}
	defer weights.Free()

	// Build the [B, L, numHeads, headDim, kernel] window of past inputs.
	windows, nextState, err := m.causalWindows(x, state, kernel, seqLen, numHeads, headDim)
	if err != nil {
		return nil, nil, err
	}
	defer windows.Free()

	prod, err := m.b.Multiply(windows, weights, m.s)
	if err != nil {
		nextState.Free()
		return nil, nil, fmt.Errorf("conv multiply: %w", err)
	}
	defer prod.Free()

	summed, err := m.b.Sum(prod, []int{-1}, false, m.s)
	if err != nil {
		nextState.Free()
		return nil, nil, fmt.Errorf("conv sum: %w", err)
	}
	defer summed.Free()

	flat, err := m.b.Reshape(summed, []int{1, seqLen, channels}, m.s)
	if err != nil {
		nextState.Free()
		return nil, nil, fmt.Errorf("conv flatten: %w", err)
	}
	defer flat.Free()

	residual, err := m.b.Add(flat, x, m.s)
	if err != nil {
		nextState.Free()
		return nil, nil, fmt.Errorf("dynamic conv residual: %w", err)
	}
	defer residual.Free()

	denom := math.Sqrt(float64(2*kernel + 1))
	scaled, err := m.b.Divide(residual, m.o.scalar(float32(denom)), m.s)
	if err != nil {
		nextState.Free()
		return nil, nil, fmt.Errorf("dynamic conv scale: %w", err)
	}
	return scaled, nextState, nil
}

// causalWindows builds [B, L, numHeads, headDim, kernel] where index j along
// the last axis is the input j steps back (0 = current token).
func (m *Model) causalWindows(x, state tensor.Array, kernel, seqLen, numHeads, headDim int) (tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	channels := shape[len(shape)-1]
	keep := kernel - 1

	// Prepend the previous call's trailing inputs; zeros on the first call.
	var prefix tensor.Array
	if state != nil {
		prefix = m.b.RetainArray(state)
	} else {
		zeros, err := m.b.Zeros([]int{shape[0], keep, channels}, tensor.Float32, m.s)
		if err != nil {
			return nil, nil, fmt.Errorf("conv pad zeros: %w", err)
		}
		prefix = zeros
	}
	defer prefix.Free()

	padded, err := m.b.ConcatenateAxis([]tensor.Array{prefix, x}, 1, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv pad: %w", err)
	}
	defer padded.Free()

	// [B, L+kernel-1, C] -> [B, L, kernel, C] with the newest tap first.
	windows := make([]tensor.Array, 0, kernel)
	for j := 0; j < kernel; j++ {
		// Tap j (backward distance j) at output position i is padded[i+kernel-1-j].
		start := kernel - 1 - j
		stop := start + seqLen
		slice, err := m.b.Slice(padded, []int{0, start, 0}, []int{shape[0], stop, channels}, []int{1, 1, 1}, m.s)
		if err != nil {
			for _, w := range windows {
				w.Free()
			}
			return nil, nil, fmt.Errorf("conv window %d: %w", j, err)
		}
		windows = append(windows, slice)
	}

	stacked, err := m.b.Stack(windows, m.s)
	for _, w := range windows {
		w.Free()
	}
	if err != nil {
		return nil, nil, fmt.Errorf("conv stack: %w", err)
	}
	defer stacked.Free()

	// Stack yields [kernel, B, L, C]; move kernel last.
	stacked, err = m.b.TransposeAxes(stacked, []int{1, 2, 3, 0}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv transpose: %w", err)
	}
	defer stacked.Free()

	out, err := m.b.Reshape(stacked, []int{shape[0], seqLen, numHeads, headDim, kernel}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv windows reshape: %w", err)
	}

	nextState, err := m.b.Slice(padded,
		[]int{0, padded.Shape()[1] - keep, 0},
		[]int{shape[0], padded.Shape()[1], channels},
		[]int{1, 1, 1}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv state: %w", err)
	}
	return out, nextState, nil
}

// relativeBias computes the learned bias-vs-distance term, [B, heads, L, L].
func (m *Model) relativeBias(a *attnWeights, lw *layerWeights, x, pos tensor.Array, seqLen, kvLen, startPos int) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	// Per-token relative states: [B, L, heads*dRel] -> [B, L, heads, dRel].
	rel, err := a.relLinear.Forward(x, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("r_proj: %w", err)
	}
	defer rel.Free()

	rel, err = m.b.Reshape(rel, []int{1, seqLen, a.numHeads, cfg.DRel}, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel reshape: %w", err)
	}
	defer rel.Free()

	rel, err = m.b.Multiply(rel, a.relScale, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel scale: %w", err)
	}
	defer rel.Free()

	rel, err = o.l2Clip(rel, float32(cfg.RelL2ClipThreshold))
	if err != nil {
		return nil, fmt.Errorf("rel l2 clip: %w", err)
	}
	defer rel.Free()

	if !lw.isLocal {
		rel, err = o.logScale(rel, pos, cfg.LogScalingAlpha, cfg.LogScalingNFloor)
		if err != nil {
			return nil, fmt.Errorf("rel log scale: %w", err)
		}
		defer rel.Free()
	}

	// Mix the bias bank: [B, L, heads, dRel] @ [dRel, extent] -> [B, L, heads, extent].
	logits, err := m.b.MatMul(rel, a.relProj, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel matmul: %w", err)
	}
	defer logits.Free()

	// [B, L, heads, extent] -> [B, heads, L, extent].
	logits, err = m.b.TransposeAxes(logits, []int{0, 2, 1, 3}, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel transpose: %w", err)
	}
	defer logits.Free()

	// Gather by distance: each query row picks the column for its distance
	// to each key, zero outside [0, extent).
	return m.gatherByDistance(logits, seqLen, kvLen, startPos)
}

// gatherByDistance turns [B, heads, L, extent] bias banks into
// [B, heads, qLen, kvLen] by selecting the column matching each distance.
func (m *Model) gatherByDistance(bank tensor.Array, seqLen, kvLen, startPos int) (tensor.Array, error) {
	extent := bank.Shape()[3]

	// Query i sits at absolute position startPos+i. With a cache the key
	// block starts earlier, at startPos-(kvLen-seqLen), so the distance to
	// key j is i-j+offset. Outside [0, extent) the bias is zero.
	offset := kvLen - seqLen
	idx := make([]int32, seqLen*kvLen)
	mask := make([]float32, seqLen*kvLen)
	for i := 0; i < seqLen; i++ {
		for j := 0; j < kvLen; j++ {
			d := i - j + offset
			if d < 0 || d >= extent {
				idx[i*kvLen+j] = 0
				mask[i*kvLen+j] = 0
			} else {
				idx[i*kvLen+j] = int32(d)
				mask[i*kvLen+j] = 1
			}
		}
	}

	idxArr, err := m.b.NewArrayFromInt32(idx, []int{seqLen, kvLen})
	if err != nil {
		return nil, fmt.Errorf("distance index: %w", err)
	}
	defer idxArr.Free()

	maskArr, err := m.b.NewArrayFromFloat32(mask, []int{1, 1, seqLen, kvLen})
	if err != nil {
		return nil, fmt.Errorf("distance mask: %w", err)
	}
	defer maskArr.Free()

	// Broadcast the index over batch and heads, then gather on the last axis.
	idxArr, err = m.b.Reshape(idxArr, []int{1, 1, seqLen, kvLen}, m.s)
	if err != nil {
		return nil, fmt.Errorf("distance index reshape: %w", err)
	}
	defer idxArr.Free()

	gathered, err := m.b.TakeAlongAxis(bank, idxArr, 3, m.s)
	if err != nil {
		return nil, fmt.Errorf("distance gather: %w", err)
	}
	defer gathered.Free()

	out, err := m.b.Multiply(gathered, maskArr, m.s)
	if err != nil {
		return nil, fmt.Errorf("distance mask apply: %w", err)
	}
	return out, nil
}

// attend computes attention over the cached keys and values. seqLen is the
// number of query positions; kvLen is the number of key positions, which is
// larger than seqLen once a decode step attends to a cached prefix.
func (m *Model) attend(q, k, v, bias, sinks tensor.Array, isLocal bool, seqLen, kvLen int) (tensor.Array, error) {
	headDim := q.Shape()[3]
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	// Expand KV heads to match query heads: [B, kvHeads, L, D] -> [B, heads, L, D].
	kvHeads := k.Shape()[1]
	qHeads := q.Shape()[1]
	if kvHeads != qHeads {
		rep := qHeads / kvHeads
		var err error
		k, err = m.repeatKV(k, rep, kvLen, headDim)
		if err != nil {
			return nil, fmt.Errorf("repeat k: %w", err)
		}
		defer k.Free()
		v, err = m.repeatKV(v, rep, kvLen, headDim)
		if err != nil {
			return nil, fmt.Errorf("repeat v: %w", err)
		}
		defer v.Free()
	}

	// scores = q @ k^T * scale, [B, heads, L, L].
	kT, err := m.b.TransposeAxes(k, []int{0, 1, 3, 2}, m.s)
	if err != nil {
		return nil, fmt.Errorf("k transpose: %w", err)
	}
	defer kT.Free()

	scores, err := m.b.MatMul(q, kT, m.s)
	if err != nil {
		return nil, fmt.Errorf("scores matmul: %w", err)
	}
	defer scores.Free()

	scores, err = m.b.Multiply(scores, m.o.scalar(scale), m.s)
	if err != nil {
		return nil, fmt.Errorf("scores scale: %w", err)
	}
	defer scores.Free()

	// Add the relative bias.
	scores, err = m.b.Add(scores, bias, m.s)
	if err != nil {
		return nil, fmt.Errorf("scores bias: %w", err)
	}
	defer scores.Free()

	// Causal mask, 0 on and below the diagonal. With a cache the query block
	// sits at the end of the key axis, so the diagonal is offset right by
	// kvLen-seqLen. A single query attending to a full prefix needs no mask.
	if seqLen > 1 {
		mask, err := m.causalMask(seqLen, kvLen)
		if err != nil {
			return nil, err
		}
		defer mask.Free()
		scores, err = m.b.Add(scores, mask, m.s)
		if err != nil {
			return nil, fmt.Errorf("scores mask: %w", err)
		}
		defer scores.Free()
	}

	// Append the sink as one extra logit column, [B, heads, L, 1].
	withSink, err := m.b.ConcatenateAxis([]tensor.Array{scores, sinks}, -1, m.s)
	if err != nil {
		return nil, fmt.Errorf("sink concat: %w", err)
	}
	defer withSink.Free()

	probs, err := m.b.SoftmaxAxis(withSink, -1, m.s)
	if err != nil {
		return nil, fmt.Errorf("softmax: %w", err)
	}
	defer probs.Free()

	// Drop the sink column.
	pshape := probs.Shape()
	probs, err = m.b.Slice(probs, []int{0, 0, 0, 0},
		[]int{pshape[0], pshape[1], pshape[2], kvLen}, []int{1, 1, 1, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("sink drop: %w", err)
	}
	defer probs.Free()

	ctx, err := m.b.MatMul(probs, v, m.s)
	if err != nil {
		return nil, fmt.Errorf("context matmul: %w", err)
	}
	return ctx, nil
}

// repeatKV expands grouped KV heads to query-head count.
func (m *Model) repeatKV(x tensor.Array, rep, kvLen, headDim int) (tensor.Array, error) {
	shape := x.Shape()
	// [B, kvHeads, L, D] -> [B, kvHeads, rep, L, D] -> [B, heads, L, D].
	exp, err := m.b.Reshape(x, []int{shape[0], shape[1], 1, kvLen, headDim}, m.s)
	if err != nil {
		return nil, err
	}
	defer exp.Free()
	exp, err = m.b.RepeatAxis(exp, rep, 2, m.s)
	if err != nil {
		return nil, err
	}
	defer exp.Free()
	return m.b.Reshape(exp, []int{shape[0], shape[1] * rep, kvLen, headDim}, m.s)
}

// causalMask builds an additive [1,1,qLen,kvLen] mask that is 0 on and below
// the diagonal and -inf above it. The query block is right-aligned against the
// keys, so query i may attend to keys 0..kvLen-qLen+i.
func (m *Model) causalMask(qLen, kvLen int) (tensor.Array, error) {
	offset := kvLen - qLen
	vals := make([]float32, qLen*kvLen)
	for i := 0; i < qLen; i++ {
		for j := 0; j < kvLen; j++ {
			if j > i+offset {
				vals[i*kvLen+j] = -1e9
			}
		}
	}
	return m.b.NewArrayFromFloat32(vals, []int{1, 1, qLen, kvLen})
}

// toHeads splits the head axis and moves it before the sequence axis:
// [B, L, heads*headDim] -> [B, heads, L, headDim].
func toHeads(x tensor.Array, heads, headDim int, m *Model) (tensor.Array, error) {
	shape := x.Shape()
	reshaped, err := m.b.Reshape(x, []int{shape[0], shape[1], heads, headDim}, m.s)
	if err != nil {
		return nil, err
	}
	// Transpose may return a view onto the reshaped buffer, so the reshape
	// cannot be freed here; the caller owns the result only.
	out, err := m.b.TransposeAxes(reshaped, []int{0, 2, 1, 3}, m.s)
	if err != nil {
		reshaped.Free()
		return nil, err
	}
	return out, nil
}

// reshapeSinks turns [B, L, heads] into [B, heads, L, 1].
func (m *Model) reshapeSinks(s tensor.Array, heads, seqLen int) (tensor.Array, error) {
	tr, err := m.b.TransposeAxes(s, []int{0, 2, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("sink transpose: %w", err)
	}
	defer tr.Free()
	out, err := m.b.Reshape(tr, []int{1, heads, seqLen, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("sink reshape: %w", err)
	}
	return out, nil
}
