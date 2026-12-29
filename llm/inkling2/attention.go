//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"
	"os"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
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

	in, err := m.projectInputs(lw, qIn, kIn, vIn, nil)
	if err != nil {
		return nil, nil, err
	}
	defer in.free()
	q, k, v := in.q, in.k, in.v
	kNormed, vNormed := in.kNormed, in.vNormed

	// Q: per-head learned scale, L2 clip, and log scaling on full layers.
	q, err = m.scaleQ(q, a, lw, pos, nil, seqLen, nil)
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
	k, cs.kvKey, err = m.keyValueConv(k, a.kConv, kNormed, prevKState, lw, seqLen, nil)
	freeArr(prevKState)
	if err != nil {
		return nil, nil, fmt.Errorf("k_sconv: %w", err)
	}
	defer k.Free()

	prevVState := cs.kvValue
	v, cs.kvValue, err = m.keyValueConv(v, a.vConv, vNormed, prevVState, lw, seqLen, nil)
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
	k, err = o.l2Clip(k, float32(cfg.QKL2ClipThreshold), nil)
	if err != nil {
		return nil, nil, fmt.Errorf("k l2 clip: %w", err)
	}
	defer k.Free()

	// V is unweighted-RMS-normalized after the head split.
	vNormed2, err := o.unweightedRMSNorm(vHeads, float32(cfg.RMSNormEPS), nil)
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
		kc, vc, cerr := m.cacheKVDtype(cache, slot, k, vNormed2)
		if cerr != nil {
			return nil, nil, cerr
		}
		defer kc.Free()
		defer vc.Free()
		kAttn, vAttn = kc, vc
		if cache.IsInitialized(slot) {
			kw, vw, cerr := cache.AppendWindow(slot, m.b.RetainArray(kc), m.b.RetainArray(vc))
			if cerr != nil {
				return nil, nil, fmt.Errorf("kv append: %w", cerr)
			}
			defer kw.Free()
			defer vw.Free()
			kAttn, vAttn = kw, vw
		} else {
			kRetained := m.b.RetainArray(kc)
			vRetained := m.b.RetainArray(vc)
			if cerr := cache.Store(slot, kRetained, vRetained); cerr != nil {
				kRetained.Free()
				vRetained.Free()
				return nil, nil, fmt.Errorf("kv store: %w", cerr)
			}
		}
	}

	// Local layers see only the trailing window of history: drop the keys no
	// query in this call can reach, then band-mask the remainder. The cache
	// trims these slots between calls too (trimLocalSlots), but it keeps a
	// slack during decode, and an uncached prefill holds every key. Without
	// this a local layer attends outside the window it was trained on.
	//
	// Without a cache the keys are only this call's tokens, which start at
	// startPos; with one they are the history from the slot's first kept
	// position (local slots drop what their window can no longer reach).
	kvStart := startPos
	if cache != nil {
		kvStart = cache.Offset(slot)
	}
	if lw.isLocal && cfg.SlidingWindow > 0 {
		kvLen := kAttn.Shape()[2]
		// The bias bank is also bounded by rel_extent, so keys older than
		// that contribute nothing anyway; this just stops the softmax from
		// paying for them.
		window := cfg.SlidingWindow
		if cfg.RelExtent > 0 && cfg.RelExtent < window {
			window = cfg.RelExtent
		}
		// Query i may see keys from startPos+i-window+1 onward, so the
		// block's first query decides the cut. The band mask below drops
		// the rest, which keeps a delta prefill consistent with a full one.
		lo := startPos - window + 1 - kvStart
		if lo > kvLen {
			lo = kvLen
		}
		if lo > 0 {
			sl, serr := m.sliceKV(kAttn, vAttn, lo)
			if serr != nil {
				return nil, nil, fmt.Errorf("window slice: %w", serr)
			}
			defer sl.k.Free()
			defer sl.v.Free()
			kAttn, vAttn = sl.k, sl.v
			kvStart += lo
		}
	}

	// Learned relative-position bias, [B, heads, L, L].
	// Take the key length from the arrays actually being attended over, so
	// a sliding-window slice that returns a shorter window still lines up.
	kvLen := kAttn.Shape()[2]
	var ctx tensor.Array
	if seqLen > 1 {
		ctx, err = m.attendPrefill(a, lw, in, q, kAttn, vAttn, pos, seqLen, kvLen, startPos, kvStart)
	} else {
		ctx, err = m.attendDecode(a, lw, in, q, kAttn, vAttn, pos, kvLen, startPos, kvStart)
	}
	if err != nil {
		return nil, nil, err
	}
	defer ctx.Free()
	if seqLen > 1 {
		if err := m.queuePrefillLayer(ctx); err != nil {
			return nil, nil, fmt.Errorf("attention eval: %w", err)
		}
	}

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
	gate, err := m.b.Sigmoid(in.gate, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("gate sigmoid: %w", err)
	}
	defer gate.Free()

	gated, err := m.b.Multiply(merged, gate, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("gate multiply: %w", err)
	}
	defer gated.Free()

	out, err := m.projectDense(a.oProj, gated)
	if out == nil && err == nil {
		out, err = a.oProj.Forward(gated, m.b, m.s)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("o_proj: %w", err)
	}
	return out, cs, nil
}

// scaleQ applies the per-head learned scale, the L2 clip, and (full layers
// only) log scaling. q is [B, L, heads*headDim]. tau, when given, is the
// log-scale factor as a [1] array computed by the caller; otherwise it is
// derived from pos here. outShape, when given, declares the returned
// layout (same size as q's); otherwise the result is flattened back to
// q's shape.
func (m *Model) scaleQ(q tensor.Array, a *attnWeights, lw *layerWeights, pos, tau tensor.Array, seqLen int, outShape []int) (tensor.Array, error) {
	o := m.o
	shape := q.Shape()
	heads := a.numHeads
	headDim := a.headDim

	// Per-head scale is [heads, headDim]; the clip kernel applies it in fp32
	// and clips in one pass. The result is cast back to q's dtype as the
	// reference's cast-back does. The kernel reads rows in memory order, so
	// with outShape the flat q goes in as is; the op-by-op eager path needs
	// the per-head view.
	qIn := q
	if outShape == nil || seqLen > 1 {
		// The op form needs the per-head view; the kernel's heads-major
		// output for several rows is derived from it too.
		qh, rerr := m.b.Reshape(q, []int{shape[0], shape[1], heads, headDim}, m.s)
		if rerr != nil {
			return nil, fmt.Errorf("q reshape: %w", rerr)
		}
		defer qh.Free()
		qIn = qh
	}
	var clipped tensor.Array
	var err error
	if !lw.isLocal && tau != nil {
		// The log scale follows the clip, so one kernel does both.
		clipped, err = o.l2ClipScaledTau(qIn, a.qScale, tau, float32(m.cfg.QKL2ClipThreshold), outShape)
	} else {
		clipped, err = o.l2ClipScaled(qIn, a.qScale, float32(m.cfg.QKL2ClipThreshold), outShape)
	}
	if err != nil {
		return nil, fmt.Errorf("q l2 clip: %w", err)
	}
	defer clipped.Free()

	out := clipped
	if !lw.isLocal && tau == nil {
		// Log scaling applies to full-attention layers only.
		ls, lerr := o.logScale(clipped, pos, m.cfg.LogScalingAlpha, m.cfg.LogScalingNFloor)
		if lerr != nil {
			return nil, fmt.Errorf("q log scale: %w", lerr)
		}
		out = ls
	}
	if outShape != nil {
		return m.b.RetainArray(out), nil
	}

	flat, ferr := m.b.Reshape(out, []int{shape[0], shape[1], heads * headDim}, m.s)
	if ferr != nil {
		if out != clipped {
			out.Free()
		}
		return nil, fmt.Errorf("q flatten: %w", ferr)
	}
	if out != clipped {
		out.Free()
	}
	return flat, nil
}

// keyValueConv applies a layer's K or V short convolution. Local layers use
// a static depthwise conv; full layers mix a static bank with per-token taps.
func (m *Model) keyValueConv(x tensor.Array, c *shortConvWeights, dynamicIn, state tensor.Array, lw *layerWeights, seqLen int, outShape []int) (tensor.Array, tensor.Array, error) {
	if c.dynamicProj == nil {
		return m.shortConv(x, c.static, state, seqLen, outShape)
	}
	return m.dynamicConv(x, c, dynamicIn, state, lw, seqLen, outShape)
}

// keyValueConvRows is keyValueConv for the compiled step's few query rows
// (see shortConvRows).
func (m *Model) keyValueConvRows(x tensor.Array, c *shortConvWeights, dynamicIn, state tensor.Array, lw *layerWeights, rows int, outShape []int) (tensor.Array, tensor.Array, error) {
	if rows == 1 {
		return m.keyValueConv(x, c, dynamicIn, state, lw, 1, outShape)
	}
	if c.dynamicProj == nil {
		return m.shortConvRows(x, c.static, state, rows, outShape)
	}
	if rows >= 1 && rows <= 8 {
		var dyn tensor.Array
		var err error
		dyn, err = m.project(c.dynamicProj, dynamicIn)
		if err != nil {
			return nil, nil, fmt.Errorf("dynamic conv proj: %w", err)
		}
		defer dyn.Free()
		numHeads := lw.attn.numKVHeads
		if out, next, kerr := m.dynConvStep(x, c.static, dyn, state, c.static.Shape()[0], numHeads, outShape); kerr == nil {
			return out, next, nil
		}
	}
	return m.dynamicConv(x, c, dynamicIn, state, lw, rows, outShape)
}

// depthwiseConv applies a [channels, kernel, 1] causal depthwise conv and
// adds the residual, scaled by 1/sqrt(kernel+1).

// causalConv1D runs a depthwise conv with left padding of kernel-1 and
// truncates to the input length.

// dynamicConv applies the full-attention K/V conv: taps are the static bank
// plus per-token weights projected from the layer input, shared per KV head.
func (m *Model) dynamicConv(x tensor.Array, c *shortConvWeights, dynamicIn, state tensor.Array, lw *layerWeights, seqLen int, outShape []int) (tensor.Array, tensor.Array, error) {
	// Per-token taps: [B, L, numHeads*kernel].
	var dyn tensor.Array
	if w := c.dynamicProj.W(); w != nil && dynamicIn.Dtype() == tensor.Float32 && dynamicIn.Size() == dynamicIn.Shape()[len(dynamicIn.Shape())-1] {
		in := dynamicIn.Shape()
		dyn = m.fusedMatVec(c.dynamicProj.W(), dynamicIn,
			append(append([]int{}, in[:len(in)-1]...), c.dynamicProj.W().Shape()[0]))
	}
	if dyn == nil {
		var err error
		dyn, err = c.dynamicProj.Forward(dynamicIn, m.b, m.s)
		if err != nil {
			return nil, nil, fmt.Errorf("dynamic conv proj: %w", err)
		}
	}
	defer dyn.Free()

	if seqLen == 1 {
		// One token: one kernel mixes the static bank with the token's taps
		// over the state window, with the residual, scale and state shift.
		numHeads := lw.attn.numKVHeads
		if out, next, kerr := m.dynConvStep(x, c.static, dyn, state, c.static.Shape()[0], numHeads, outShape); kerr == nil {
			return out, next, nil
		}
	}
	return m.dynamicConvOps(x, c, dyn, state, lw, seqLen)
}

// dynamicConvOps is dynamicConv's multi-token form: the static bank and the
// per-token taps are broadcast against a window of past inputs.
func (m *Model) dynamicConvOps(x tensor.Array, c *shortConvWeights, dyn, state tensor.Array, lw *layerWeights, seqLen int) (tensor.Array, tensor.Array, error) {
	numHeads := lw.attn.numKVHeads
	headDim := lw.attn.headDim
	kernel := c.static.Shape()[0]
	channels := numHeads * headDim

	dyn, err := m.b.Reshape(dyn, []int{1, seqLen, numHeads, 1, kernel}, m.s)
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

// relativeBias computes the learned bias-vs-distance term for a single query,
// [B, heads, 1, kvLen], from the r_proj output relIn.
func (m *Model) relativeBias(a *attnWeights, lw *layerWeights, relIn, pos tensor.Array, kvLen, startPos, kvStart int) (tensor.Array, error) {
	bank, err := m.relativeBank(a, lw, relIn, pos, 1)
	if err != nil {
		return nil, err
	}
	defer bank.Free()
	return m.gatherByDistance(bank, kvLen, startPos-kvStart)
}

// relativeBank computes each query's bias-vs-distance profile per head,
// [B, heads, L, extent], from the r_proj output relIn.
func (m *Model) relativeBank(a *attnWeights, lw *layerWeights, relIn, pos tensor.Array, seqLen int) (tensor.Array, error) {
	logits, err := m.relativeBankRows(a, lw, relIn, pos, seqLen, tensor.Float32)
	if err != nil {
		return nil, err
	}
	defer logits.Free()
	return m.b.TransposeAxes(logits, []int{0, 2, 1, 3}, m.s)
}

// relativeBankRows is relativeBank as [B, L, heads, extent] in dtype dt.
func (m *Model) relativeBankRows(a *attnWeights, lw *layerWeights, relIn, pos tensor.Array, seqLen int, dt tensor.Dtype) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	// Per-token relative states: [B, L, heads*dRel] -> [B, L, heads, dRel].
	rel, err := m.b.Reshape(relIn, []int{1, seqLen, a.numHeads, cfg.DRel}, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel reshape: %w", err)
	}
	defer rel.Free()

	rel, err = o.l2ClipScaled(rel, a.relScale, float32(cfg.RelL2ClipThreshold), nil)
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
	proj := m.w.float32For(a.relProj, rel)
	if dt != tensor.Float32 {
		if rel, err = m.b.AsType(rel, dt, m.s); err != nil {
			return nil, err
		}
		defer rel.Free()
		if proj, err = m.b.AsType(proj, dt, m.s); err != nil {
			return nil, err
		}
		defer proj.Free()
	}
	logits, err := m.b.MatMul(rel, proj, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel matmul: %w", err)
	}
	return logits, nil
}

// gatherByDistance turns a single query's [B, heads, 1, extent] bias bank
// into [B, heads, 1, kvLen] by selecting the column for each key's distance;
// offset is the query's position relative to the first key. Outside
// [0, extent) the bias is zero.
func (m *Model) gatherByDistance(bank tensor.Array, kvLen, offset int) (tensor.Array, error) {
	extent := bank.Shape()[3]

	// The run is the same for every layer at a given offset, so it is
	// cached rather than rebuilt per layer per token.
	idx, mask := m.decodeDistance(offset, extent, kvLen)

	idxArr, err := m.b.NewArrayFromInt32(idx, []int{1, 1, 1, kvLen})
	if err != nil {
		return nil, fmt.Errorf("distance index: %w", err)
	}
	defer idxArr.Free()
	maskArr, err := m.b.NewArrayFromFloat32(mask, []int{1, 1, 1, kvLen})
	if err != nil {
		return nil, fmt.Errorf("distance mask: %w", err)
	}
	defer maskArr.Free()

	gathered, err := m.b.TakeAlongAxis(bank, idxArr, 3, m.s)
	if err != nil {
		return nil, fmt.Errorf("distance gather: %w", err)
	}
	defer gathered.Free()
	return m.b.Multiply(gathered, maskArr, m.s)
}

// attend runs single-query attention over the cached keys and values. bias
// is the additive mask. The attention sink is one extra logit per head that
// enters the softmax denominator only, which is exactly SDPA's sinks
// argument, so this is one fused kernel with native GQA.
func (m *Model) attend(q, k, v, bias, sinks tensor.Array) (tensor.Array, error) {
	k, v, err := m.sdpaKV(q, k, v)
	if err != nil {
		return nil, err
	}
	defer k.Free()
	defer v.Free()
	scale := float32(1.0 / math.Sqrt(float64(q.Shape()[3])))
	flat, err := m.b.Reshape(sinks, []int{q.Shape()[1]}, m.s)
	if err != nil {
		return nil, fmt.Errorf("sink reshape: %w", err)
	}
	defer flat.Free()
	return m.b.FastScaledDotProductAttention(q, k, v, scale, "array", bias, flat, m.s)
}

// cacheKV is the dtype the K/V cache stores: K is L2-clipped and V
// RMS-normalized, so fp16 holds them, and half the bytes is what a long
// context's attention reads and keeps resident. INKLING2_KV_F32=1 keeps fp32.
var cacheKV = func() tensor.Dtype {
	if os.Getenv("INKLING2_KV_F32") != "" {
		return tensor.Float32
	}
	return tensor.Float16
}()

// cacheKVDtype returns k and v in the dtype slot stores: cacheKV for a new
// slot, or whatever an existing slot already holds, such as a prefix
// restored from an older store.
func (m *Model) cacheKVDtype(cache *llm.KVCache, slot int, k, v tensor.Array) (tensor.Array, tensor.Array, error) {
	dt := cacheKV
	if cache.IsInitialized(slot) {
		if l, err := cache.Get(slot); err == nil && l != nil && l.K != nil {
			dt = l.K.Dtype()
		}
	}
	kc, err := castTo(m.b, k, dt, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("kv cast: %w", err)
	}
	vc, err := castTo(m.b, v, dt, m.s)
	if err != nil {
		kc.Free()
		return nil, nil, fmt.Errorf("kv cast: %w", err)
	}
	return kc, vc, nil
}

// castTo returns a in dtype dt, as a new reference the caller frees.
func castTo(b tensor.Backend, a tensor.Array, dt tensor.Dtype, s tensor.Stream) (tensor.Array, error) {
	if a.Dtype() == dt {
		return b.RetainArray(a), nil
	}
	return b.AsType(a, dt, s)
}

// sdpaKV returns cached K and V for MLX's SDPA: an fp16 cache meeting a
// wider query is read as fp32, the dtype the op paths were written for.
func (m *Model) sdpaKV(q, k, v tensor.Array) (tensor.Array, tensor.Array, error) {
	dt := k.Dtype()
	if dt == tensor.Float16 && q.Dtype() != tensor.Float16 {
		dt = tensor.Float32
	}
	kc, err := castTo(m.b, k, dt, m.s)
	if err != nil {
		return nil, nil, err
	}
	vc, err := castTo(m.b, v, dt, m.s)
	if err != nil {
		kc.Free()
		return nil, nil, err
	}
	return kc, vc, nil
}

// attendDecode is attention for one query position.
func (m *Model) attendDecode(a *attnWeights, lw *layerWeights, in *attnInputs, q, k, v, pos tensor.Array, kvLen, startPos, kvStart int) (tensor.Array, error) {
	bias, err := m.relativeBias(a, lw, in.rel, pos, kvLen, startPos, kvStart)
	if err != nil {
		return nil, fmt.Errorf("relative bias: %w", err)
	}
	defer bias.Free()
	sinks, err := m.reshapeSinks(in.sink, a.numHeads, 1)
	if err != nil {
		return nil, err
	}
	defer sinks.Free()
	return m.attend(q, k, v, bias, sinks)
}

// attendPrefill is attention for several query positions. The sink varies
// per query here, so it cannot use SDPA's per-head sinks; instead K and V
// gain one all-zero row, whose score is 0 plus its mask entry, and the mask
// carries each query's sink logit there. The bias bank gains the sink and a
// zero column, so one gather builds the whole mask: bias for in-range keys,
// zero for keys past the bank, the sink for the extra row.
func (m *Model) attendPrefill(a *attnWeights, lw *layerWeights, in *attnInputs, q, k, v, pos tensor.Array, seqLen, kvLen, startPos, kvStart int) (tensor.Array, error) {
	b, s := m.b, m.s
	sinks, err := m.reshapeSinks(in.sink, a.numHeads, seqLen)
	if err != nil {
		return nil, err
	}
	defer sinks.Free()

	// The fused kernel covers the whole computation below with nothing
	// materialized; every key in the (already window-sliced) buffer is valid.
	// It takes the bank in its own row layout and dtype, and returns
	// [B, L, Hq, D] where the caller wants [B, Hq, L, D].
	if fusedPrefillAttention() && m.b.Name() == "metal" {
		bankRows, err := m.relativeBankRows(a, lw, in.rel, pos, seqLen, relAttnDtype)
		if err != nil {
			return nil, fmt.Errorf("relative bias: %w", err)
		}
		out, ferr := m.fusedRelativeAttention(q, k, v, bankRows, sinks, 0, localWindow(lw.isLocal, m.cfg))
		bankRows.Free()
		if ferr == nil {
			merged, terr := b.TransposeAxes(out, []int{0, 2, 1, 3}, s)
			out.Free()
			if terr != nil {
				return nil, fmt.Errorf("relative attention transpose: %w", terr)
			}
			return merged, nil
		}
	}
	bank, err := m.relativeBank(a, lw, in.rel, pos, seqLen)
	if err != nil {
		return nil, fmt.Errorf("relative bias: %w", err)
	}
	defer bank.Free()
	return m.attendPrefillGathered(a, lw, q, k, v, bank, sinks, seqLen, kvLen, startPos, kvStart)
}

// fusedPrefillAttention reports whether prefill attention should take the
// fused kernel. SINTER_FUSED_PREFILL=0 forces the eager path, for A/B runs.
func fusedPrefillAttention() bool {
	return os.Getenv("SINTER_FUSED_PREFILL") != "0"
}

// relAttnDtype is the fused prefill attention's input dtype: half reads
// faster than bf16, which the kernel would convert, and rounds less.
var relAttnDtype = tensor.Float16

// attendPrefillGathered is the op-by-op prefill attention: the gathered
// distance bias and band mask are materialized and handed to the fast SDPA
// with a zero key row standing for the sink. extent is the bank's distance
// count.
func (m *Model) attendPrefillGathered(a *attnWeights, lw *layerWeights, q, k, v, bank, sinks tensor.Array, seqLen, kvLen, startPos, kvStart int) (tensor.Array, error) {
	b, s := m.b, m.s
	extent := bank.Shape()[3]
	zeroCol, err := b.Zeros([]int{1, a.numHeads, seqLen, 1}, bank.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer zeroCol.Free()
	sinkCol, err := b.AsType(sinks, bank.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer sinkCol.Free()
	full, err := b.ConcatenateAxis([]tensor.Array{bank, zeroCol, sinkCol}, 3, s)
	if err != nil {
		return nil, fmt.Errorf("bias bank extend: %w", err)
	}
	defer full.Free()

	tab, err := m.prefillTable(seqLen, kvLen, startPos, kvStart, localWindow(lw.isLocal, m.cfg), extent)
	if err != nil {
		return nil, err
	}
	gathered, err := b.TakeAlongAxis(full, tab.idx, 3, s)
	if err != nil {
		return nil, fmt.Errorf("distance gather: %w", err)
	}
	defer gathered.Free()
	mask, err := b.Add(gathered, tab.band, s)
	if err != nil {
		return nil, fmt.Errorf("attention mask: %w", err)
	}
	defer mask.Free()

	k, v, err = m.sdpaKV(q, k, v)
	if err != nil {
		return nil, err
	}
	defer k.Free()
	defer v.Free()
	ks := k.Shape()
	zk, err := b.Zeros([]int{ks[0], ks[1], 1, ks[3]}, k.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer zk.Free()
	kz, err := b.ConcatenateAxis([]tensor.Array{k, zk}, 2, s)
	if err != nil {
		return nil, fmt.Errorf("sink key row: %w", err)
	}
	defer kz.Free()
	zv, err := b.Zeros([]int{ks[0], ks[1], 1, v.Shape()[3]}, v.Dtype(), s)
	if err != nil {
		return nil, err
	}
	defer zv.Free()
	vz, err := b.ConcatenateAxis([]tensor.Array{v, zv}, 2, s)
	if err != nil {
		return nil, fmt.Errorf("sink value row: %w", err)
	}
	defer vz.Free()

	scale := float32(1.0 / math.Sqrt(float64(q.Shape()[3])))
	return b.FastScaledDotProductAttention(q, kz, vz, scale, "array", mask, nil, s)
}

// localWindow returns the sliding window for a local layer, or 0 when the
// layer sees the whole prefix.
func localWindow(isLocal bool, cfg *Config) int {
	if !isLocal {
		return 0
	}
	w := cfg.SlidingWindow
	if cfg.RelExtent > 0 && cfg.RelExtent < w {
		w = cfg.RelExtent
	}
	return w
}

// kvView is a [B, heads, L, D] K/V pair sliced from lo onward along L.
type kvView struct{ k, v tensor.Array }

// sliceKV returns K/V views starting at position lo along the key axis.
func (m *Model) sliceKV(k, v tensor.Array, lo int) (kvView, error) {
	ks := k.Shape()
	start := []int{0, 0, lo, 0}
	stop := []int{ks[0], ks[1], ks[2], ks[3]}
	strides := []int{1, 1, 1, 1}
	kk, err := m.b.Slice(k, start, stop, strides, m.s)
	if err != nil {
		return kvView{}, fmt.Errorf("slice k: %w", err)
	}
	vv, err := m.b.Slice(v, start, stop, strides, m.s)
	if err != nil {
		kk.Free()
		return kvView{}, fmt.Errorf("slice v: %w", err)
	}
	return kvView{k: kk, v: vv}, nil
}

// toHeads splits the head axis and moves it before the sequence axis:
// [B, L, heads*headDim] -> [B, heads, L, headDim].
func toHeads(x tensor.Array, heads, headDim int, m *Model) (tensor.Array, error) {
	shape := x.Shape()
	reshaped, err := m.b.Reshape(x, []int{shape[0], shape[1], heads, headDim}, m.s)
	if err != nil {
		return nil, err
	}
	defer reshaped.Free()
	return m.b.TransposeAxes(reshaped, []int{0, 2, 1, 3}, m.s)
}

// reshapeSinks turns [B, L, heads] into [B, heads, L, 1].
func (m *Model) reshapeSinks(s tensor.Array, heads, seqLen int) (tensor.Array, error) {
	if seqLen == 1 {
		// [1, 1, heads] and [1, heads, 1, 1] are the same memory.
		return m.b.Reshape(s, []int{1, heads, 1, 1}, m.s)
	}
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

// decodeDistance returns the distance index and in-range mask for a single
// query at key offset `offset`. The row is offset, offset-1, ... across the
// keys, so it is identical for every layer and token at the same context
// length; the result is cached and grown on demand.
func (m *Model) decodeDistance(offset, extent, kvLen int) ([]int32, []float32) {
	if cap(m.distIdx) < kvLen {
		m.distIdx = make([]int32, kvLen)
		m.distMask = make([]float32, kvLen)
	}
	idx := m.distIdx[:kvLen]
	mask := m.distMask[:kvLen]
	for j := 0; j < kvLen; j++ {
		d := offset - j
		if d < 0 || d >= extent {
			idx[j] = 0
			mask[j] = 0
		} else {
			idx[j] = int32(d)
			mask[j] = 1
		}
	}
	return idx, mask
}

// attnInputs are one layer visit's projected attention inputs. kNormed and
// vNormed are the normalized k and v inputs, which the dynamic convs read.
type attnInputs struct {
	q, gate, rel, sink, k, v tensor.Array
	kNormed, vNormed         tensor.Array
}

func (p *attnInputs) free() {
	for _, a := range []tensor.Array{p.q, p.gate, p.rel, p.sink, p.k, p.v, p.kNormed, p.vNormed} {
		freeArr(a)
	}
}

// projectInputs normalizes the q, k and v inputs and runs every projection
// that reads them. On a local layer without loop messages all three inputs
// are the same array under the same norm, so one norm and one merged matmul
// produce everything; otherwise k and v are projected separately. qkv, when
// given, is [1, 1, 3, H] with qIn, kIn and vIn as its rows, and one norm
// covers all three when they share a norm weight.
func (m *Model) projectInputs(lw *layerWeights, qIn, kIn, vIn, qkv tensor.Array) (*attnInputs, error) {
	a := lw.attn
	eps := float32(m.cfg.RMSNormEPS)
	normWeight := func(w tensor.Array) tensor.Array {
		if w == nil {
			return lw.inputNorm
		}
		return w
	}
	norm := func(x, w tensor.Array) (tensor.Array, error) {
		return m.o.rmsNorm(x, normWeight(w), eps)
	}

	p := &attnInputs{}
	var qNormed tensor.Array
	var err error
	if w := normWeight(lw.qInputNorm); qkv != nil && normWeight(lw.kInputNorm) == w && normWeight(lw.vInputNorm) == w {
		all, nerr := norm(qkv, w)
		if nerr != nil {
			return nil, fmt.Errorf("qkv norm: %w", nerr)
		}
		defer all.Free()
		h := qkv.Shape()[3]
		for i, dst := range []*tensor.Array{&qNormed, &p.kNormed, &p.vNormed} {
			row, serr := m.b.Slice(all, []int{0, 0, i, 0}, []int{1, 1, i + 1, h}, []int{1, 1, 1, 1}, m.s)
			if serr == nil {
				*dst, serr = m.b.Reshape(row, []int{1, 1, h}, m.s)
				row.Free()
			}
			if serr != nil {
				freeArr(qNormed)
				p.free()
				return nil, fmt.Errorf("qkv norm rows: %w", serr)
			}
		}
	} else if qNormed, err = norm(qIn, lw.qInputNorm); err != nil {
		return nil, fmt.Errorf("q norm: %w", err)
	}
	defer qNormed.Free()

	shared := len(a.inSplit) == 6 && qIn == kIn && kIn == vIn
	// Only a one-row call drops the unused k and v rows: MLX picks its
	// multi-row matmul kernels by output width, which would round prefill
	// differently from the merged projection.
	proj := a.inProj
	if !shared && a.inProjQ != nil && qNormed.Shape()[1] == 1 {
		proj = a.inProjQ
	}
	merged, err := m.project(proj, qNormed)
	if err != nil {
		return nil, fmt.Errorf("input projections: %w", err)
	}
	defer merged.Free()
	shape := merged.Shape()
	cols := func(lo, hi int) (tensor.Array, error) {
		return m.b.Slice(merged, []int{0, 0, lo}, []int{shape[0], shape[1], hi}, []int{1, 1, 1}, m.s)
	}
	outs := []*tensor.Array{&p.q, &p.gate, &p.rel, &p.sink, &p.k, &p.v}
	n := 4
	if shared {
		n = 6
	}
	lo := 0
	for i := 0; i < n; i++ {
		if *outs[i], err = cols(lo, a.inSplit[i]); err != nil {
			p.free()
			return nil, fmt.Errorf("input projection split: %w", err)
		}
		lo = a.inSplit[i]
	}
	// The fused kernels index their inputs as packed rows. One row is
	// packed wherever the slice starts; several rows of a column slice are
	// strided, so the pieces that feed a kernel are copied. Gate and sink
	// only meet backend ops, which honour strides.
	if shape[1] > 1 {
		kernelFed := []int{0, 2}
		if shared {
			kernelFed = append(kernelFed, 4, 5)
		}
		for _, i := range kernelFed {
			cp, cerr := m.o.packed(*outs[i])
			if cerr != nil {
				p.free()
				return nil, fmt.Errorf("input projection copy: %w", cerr)
			}
			(*outs[i]).Free()
			*outs[i] = cp
		}
	}
	if shared {
		p.kNormed = m.b.RetainArray(qNormed)
		p.vNormed = m.b.RetainArray(qNormed)
		return p, nil
	}

	if p.kNormed == nil {
		if p.kNormed, err = norm(kIn, lw.kInputNorm); err != nil {
			p.free()
			return nil, fmt.Errorf("k norm: %w", err)
		}
		if p.vNormed, err = norm(vIn, lw.vInputNorm); err != nil {
			p.free()
			return nil, fmt.Errorf("v norm: %w", err)
		}
	}
	if p.k, err = m.project(a.kProj, p.kNormed); err != nil {
		p.free()
		return nil, fmt.Errorf("k_proj: %w", err)
	}
	if p.v, err = m.project(a.vProj, p.vNormed); err != nil {
		p.free()
		return nil, fmt.Errorf("v_proj: %w", err)
	}
	return p, nil
}

// prefillTab is one chunk geometry's attention tables, [1, 1, L, kvLen+1]:
// idx selects each key's column of the extended bias bank, band is 0 where
// the key is visible and -1e9 where it is not. The last key column is the
// sink row.
type prefillTab struct{ idx, band tensor.Array }

type prefillKey struct{ seqLen, kvLen, startPos, kvStart, window, extent int }

// prefillTable returns the tables for one chunk geometry, built on the GPU
// and shared by every layer visit with that geometry until the forward pass
// ends.
func (m *Model) prefillTable(seqLen, kvLen, startPos, kvStart, window, extent int) (*prefillTab, error) {
	key := prefillKey{seqLen, kvLen, startPos, kvStart, window, extent}
	if t, ok := m.prefillTabs[key]; ok {
		return t, nil
	}
	b, s := m.b, m.s
	var keep []tensor.Array
	defer func() {
		for _, a := range keep {
			a.Free()
		}
	}()
	i32 := func(v int) (tensor.Array, error) {
		a, err := b.NewArrayFromInt32([]int32{int32(v)}, []int{1})
		keep = append(keep, a)
		return a, err
	}
	track := func(a tensor.Array, err error) (tensor.Array, error) {
		if a != nil {
			keep = append(keep, a)
		}
		return a, err
	}

	// d[i][j] = (startPos+i) - (kvStart+j): query position minus key position.
	qi, err := track(b.Arange(0, float64(seqLen), 1, tensor.Int32, s))
	if err != nil {
		return nil, err
	}
	qi, err = track(b.Reshape(qi, []int{seqLen, 1}, s))
	if err != nil {
		return nil, err
	}
	off, err := i32(startPos - kvStart)
	if err != nil {
		return nil, err
	}
	qi, err = track(b.Add(qi, off, s))
	if err != nil {
		return nil, err
	}
	kj, err := track(b.Arange(0, float64(kvLen), 1, tensor.Int32, s))
	if err != nil {
		return nil, err
	}
	d, err := track(b.Subtract(qi, kj, s))
	if err != nil {
		return nil, err
	}

	zero, err := i32(0)
	if err != nil {
		return nil, err
	}
	causal, err := track(mlx.LessEqual(zero.(*mlx.Array), d.(*mlx.Array), s.(*mlx.Stream)))
	if err != nil {
		return nil, err
	}
	hi, err := i32(extent - 1)
	if err != nil {
		return nil, err
	}
	inBank, err := track(mlx.LessEqual(d.(*mlx.Array), hi.(*mlx.Array), s.(*mlx.Stream)))
	if err != nil {
		return nil, err
	}
	inBank, err = track(b.Multiply(inBank, causal, s))
	if err != nil {
		return nil, err
	}
	zeroCol, err := i32(extent)
	if err != nil {
		return nil, err
	}
	idx, err := track(b.Where(inBank, d, zeroCol, s))
	if err != nil {
		return nil, err
	}

	visible := causal
	if window > 0 {
		w, err := i32(window - 1)
		if err != nil {
			return nil, err
		}
		inWindow, err := track(mlx.LessEqual(d.(*mlx.Array), w.(*mlx.Array), s.(*mlx.Stream)))
		if err != nil {
			return nil, err
		}
		if visible, err = track(b.Multiply(causal, inWindow, s)); err != nil {
			return nil, err
		}
	}
	zf, err := track(b.Zeros([]int{1}, tensor.Float32, s))
	if err != nil {
		return nil, err
	}
	neg, err := track(b.NewArrayFromFloat32([]float32{-1e9}, []int{1}))
	if err != nil {
		return nil, err
	}
	band, err := track(b.Where(visible, zf, neg, s))
	if err != nil {
		return nil, err
	}

	// The sink row: always visible, reads the bank's last column.
	sinkIdx := make([]int32, seqLen)
	for i := range sinkIdx {
		sinkIdx[i] = int32(extent + 1)
	}
	si, err := track(b.NewArrayFromInt32(sinkIdx, []int{seqLen, 1}))
	if err != nil {
		return nil, err
	}
	sb, err := track(b.Zeros([]int{seqLen, 1}, tensor.Float32, s))
	if err != nil {
		return nil, err
	}

	t := &prefillTab{}
	full, err := track(b.ConcatenateAxis([]tensor.Array{idx, si}, 1, s))
	if err != nil {
		return nil, err
	}
	if t.idx, err = b.Reshape(full, []int{1, 1, seqLen, kvLen + 1}, s); err != nil {
		return nil, err
	}
	full, err = track(b.ConcatenateAxis([]tensor.Array{band, sb}, 1, s))
	if err != nil {
		t.idx.Free()
		return nil, err
	}
	if t.band, err = b.Reshape(full, []int{1, 1, seqLen, kvLen + 1}, s); err != nil {
		t.idx.Free()
		return nil, err
	}
	if m.prefillTabs == nil {
		m.prefillTabs = map[prefillKey]*prefillTab{}
	}
	m.prefillTabs[key] = t
	return t, nil
}

// queuePrefillLayer schedules a prefill layer's attention output and waits
// for the previous layer's. MLX evaluates lazily, and until a chunk's graph
// is realized every layer's intermediates stay live: tens of GB at a
// 2048-token chunk. Waiting on each layer keeps the peak near the weights
// plus a layer's working set; waiting on the one before lets the GPU run
// that layer while the next one's graph is built, for about one more
// working set.
func (m *Model) queuePrefillLayer(a tensor.Array) error {
	if err := a.AsyncEval(); err != nil {
		return err
	}
	prev := m.prefillQueued
	m.prefillQueued = m.b.RetainArray(a)
	if prev == nil {
		return nil
	}
	defer prev.Free()
	return prev.Eval()
}

// drainPrefillQueue waits for the last queued prefill layer.
func (m *Model) drainPrefillQueue() {
	if m.prefillQueued != nil {
		_ = m.prefillQueued.Eval()
		m.prefillQueued.Free()
		m.prefillQueued = nil
	}
}

// freePrefillTables drops the tables built during a forward pass.
func (m *Model) freePrefillTables() {
	for k, t := range m.prefillTabs {
		t.idx.Free()
		t.band.Free()
		delete(m.prefillTabs, k)
	}
}
