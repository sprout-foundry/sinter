//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledRunLayer is runLayer with the cache state passed explicitly instead
// of through a KVCache. The K/V buffers are fixed capacity and the new row is
// written by an in-graph Where-scatter. It returns the new hidden state and,
// on a block boundary, the grown block stack.
func (m *Model) compiledRunLayer(st *compiledState, lw *layerWeights, h, blocks, messages tensor.Array, slot int) (tensor.Array, tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	blockResidual := h

	normedResidual, err := o.unweightedRMSNorm(blockResidual, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, nil, fmt.Errorf("block residual norm: %w", err)
	}
	defer normedResidual.Free()

	attnIn := h
	var attnInOwned tensor.Array
	var qSrc, kSrc, vSrc tensor.Array
	if lw.attentionInputQuery != nil {
		attnIn, err = m.blockAttention(lw.attentionInputQuery, blocks, normedResidual)
		if err != nil {
			return nil, nil, fmt.Errorf("attention_input: %w", err)
		}
		attnInOwned = attnIn

		if lw.isLocal {
			qSrc, kSrc, vSrc = attnIn, attnIn, attnIn
		} else {
			qSrc, kSrc, vSrc, err = m.splitQueries(attnIn, 1)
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

	qIn, kIn, vIn := qSrc, kSrc, vSrc
	var qOwned, kOwned, vOwned tensor.Array
	if messages != nil {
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

	kvState, postState := m.compiledConvStates(st, slot)

	// kvState/postState are the slot's live arrays, not copies: they are
	// closure inputs and are freed by the shim, so they must not be released
	// here.
	attnOut, newKV, newPost, err := m.compiledAttention(st, lw, qIn, kIn, vIn, slot, kvState, postState)
	if err != nil {
		return nil, nil, err
	}
	defer attnOut.Free()

	convOut := attnOut

	residual := convOut
	var newBlocks tensor.Array
	if cfg.isBlockBoundary(lw.index) {
		if newBlocks, err = m.appendBlock(blocks, normedResidual); err != nil {
			return nil, nil, err
		}
		blocks = newBlocks
	} else {
		sum, serr := m.b.Add(blockResidual, convOut, m.s)
		if serr != nil {
			return nil, nil, fmt.Errorf("residual add: %w", serr)
		}
		residual = sum
		defer sum.Free()
	}

	mlpNorm, err := o.unweightedRMSNorm(residual, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, nil, fmt.Errorf("mlp input norm: %w", err)
	}
	defer mlpNorm.Free()

	mlpIn, err := m.blockAttention(lw.mlpInputQuery, blocks, mlpNorm)
	if err != nil {
		return nil, nil, fmt.Errorf("mlp_input: %w", err)
	}
	defer mlpIn.Free()

	if messages != nil {
		gated, gerr := m.applyMessageGate(lw.mlpMessageGate, mlpIn, messages, 3)
		if gerr != nil {
			return nil, nil, fmt.Errorf("mlp message gate: %w", gerr)
		}
		mlpIn.Free()
		mlpIn = gated
	}

	normed, err := o.rmsNorm(mlpIn, lw.postAttnNorm, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, nil, fmt.Errorf("post_attention_layernorm: %w", err)
	}
	defer normed.Free()

	mlpOut, err := m.moe(lw.mlp, normed)
	if err != nil {
		return nil, nil, err
	}
	defer mlpOut.Free()

	// Post-MLP conv, then the residual add.
	// newPost is the packed pair (attn|mlp); the MLP conv needs its second
	// half, and the first half is already the updated post-attention window.
	attnWindow, mlpWindow, err := m.splitConvPair(newPost)
	newPost.Free()
	if err != nil {
		return nil, nil, err
	}
	defer attnWindow.Free()
	defer mlpWindow.Free()
	mlpConv, newPostMLP, err := m.shortConv(mlpOut, lw.postMLPConv, mlpWindow, 1)
	if err != nil {
		return nil, nil, fmt.Errorf("post_mlp_convolution: %w", err)
	}
	defer mlpConv.Free()
	defer newPostMLP.Free()

	out, err := m.b.Add(residual, mlpConv, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("mlp residual add: %w", err)
	}

	if m.dtype != tensor.Float32 && out.Dtype() != m.dtype {
		cast, cerr := m.b.AsType(out, m.dtype, m.s)
		out.Free()
		if cerr != nil {
			return nil, nil, fmt.Errorf("layer dtype cast: %w", cerr)
		}
		out = cast
	}

	packedPost, err := m.joinConvPair(attnWindow, newPostMLP)
	if err != nil {
		out.Free()
		return nil, nil, err
	}
	st.kvConvs[slot] = newKV
	st.postConvs[slot] = packedPost
	return out, newBlocks, nil
}

// compiledConvStates splits a slot's packed conv state into the k/v window
// and the post-attention window.
func (m *Model) compiledConvStates(st *compiledState, slot int) (tensor.Array, tensor.Array) {
	return st.kvConvs[slot], st.postConvs[slot]
}

// compiledAttention is attention() against the fixed-capacity K/V buffers:
// the new row is scattered in with Where(arange(cap) == pos), attention runs
// over the padded buffer under an additive mask, and the whole buffer is
// returned as the updated state.
func (m *Model) compiledAttention(st *compiledState, lw *layerWeights, qIn, kIn, vIn tensor.Array, slot int, kvState, postState tensor.Array) (tensor.Array, tensor.Array, tensor.Array, error) {
	cfg := m.cfg
	o := m.o
	a := lw.attn

	normed := func(x tensor.Array, w tensor.Array) (tensor.Array, error) {
		if w == nil {
			w = lw.inputNorm
		}
		return o.rmsNorm(x, w, float32(cfg.RMSNormEPS))
	}

	qNormed, err := normed(qIn, lw.qInputNorm)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("q norm: %w", err)
	}
	defer qNormed.Free()
	kNormed, err := normed(kIn, lw.kInputNorm)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("k norm: %w", err)
	}
	defer kNormed.Free()
	vNormed, err := normed(vIn, lw.vInputNorm)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("v norm: %w", err)
	}
	defer vNormed.Free()

	q, err := a.qProj.Forward(qNormed, m.b, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("q_proj: %w", err)
	}
	defer q.Free()
	k, err := a.kProj.Forward(kNormed, m.b, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("k_proj: %w", err)
	}
	defer k.Free()
	v, err := a.vProj.Forward(vNormed, m.b, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("v_proj: %w", err)
	}
	defer v.Free()

	q, err = m.scaleQ(q, a, lw, st.pos, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	defer q.Free()

	// Split the packed conv state into its two halves.
	kvK, kvV, err := m.splitConvPair(kvState)
	if err != nil {
		return nil, nil, nil, err
	}
	defer kvK.Free()
	defer kvV.Free()

	k, newKVK, err := m.keyValueConv(k, a.kConv, kNormed, kvK, lw, 1)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("k_sconv: %w", err)
	}
	defer k.Free()
	v, newKVV, err := m.keyValueConv(v, a.vConv, vNormed, kvV, lw, 1)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("v_sconv: %w", err)
	}
	defer v.Free()

	q, err = toHeads(q, a.numHeads, a.headDim, m)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("q heads: %w", err)
	}
	defer q.Free()
	k, err = toHeads(k, a.numKVHeads, a.headDim, m)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("k heads: %w", err)
	}
	defer k.Free()
	vHeads, err := toHeads(v, a.numKVHeads, a.headDim, m)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("v heads: %w", err)
	}
	defer vHeads.Free()

	k, err = o.l2Clip(k, float32(cfg.QKL2ClipThreshold))
	if err != nil {
		return nil, nil, nil, fmt.Errorf("k l2 clip: %w", err)
	}
	defer k.Free()
	vNormed2, err := o.unweightedRMSNorm(vHeads, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, nil, nil, fmt.Errorf("v norm: %w", err)
	}
	defer vNormed2.Free()

	// Scatter the new row into the fixed-capacity buffers.
	kBuf, err := m.b.Where(st.rowMask, k, st.kBufs[slot], m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("k scatter: %w", err)
	}
	vBuf, err := m.b.Where(st.rowMask, vNormed2, st.vBufs[slot], m.s)
	if err != nil {
		kBuf.Free()
		return nil, nil, nil, fmt.Errorf("v scatter: %w", err)
	}
	st.kBufs[slot] = kBuf
	st.vBufs[slot] = vBuf

	// Attention over the padded buffer under the causal + window mask.
	kvLen := kBuf.Shape()[2]
	bias, err := m.relativeBiasTensorPos(st, a, lw, qNormed)
	if err != nil {
		kBuf.Free()
		vBuf.Free()
		return nil, nil, nil, fmt.Errorf("relative bias: %w", err)
	}
	defer bias.Free()

	sinks, err := a.sink.Forward(qNormed, m.b, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("sink_proj: %w", err)
	}
	defer sinks.Free()
	sinks, err = m.reshapeSinks(sinks, a.numHeads, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	defer sinks.Free()

	band := st.fullBand
	if lw.isLocal {
		band = st.localBand
	}
	mask, err := m.b.Add(bias, band, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("attention mask: %w", err)
	}
	defer mask.Free()
	ctx, err := m.attend(q, kBuf, vBuf, mask, sinks, lw.isLocal, 1, kvLen, 0, 0)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("attend: %w", err)
	}
	defer ctx.Free()

	merged, err := m.b.TransposeAxes(ctx, []int{0, 2, 1, 3}, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("attn transpose: %w", err)
	}
	defer merged.Free()
	merged, err = m.b.Reshape(merged, []int{1, 1, a.numHeads * a.headDim}, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("attn reshape: %w", err)
	}
	defer merged.Free()

	gate, err := a.gate.Forward(qNormed, m.b, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("gate_proj: %w", err)
	}
	defer gate.Free()
	gate, err = m.b.Sigmoid(gate, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("gate sigmoid: %w", err)
	}
	defer gate.Free()
	gated, err := m.b.Multiply(merged, gate, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("gate multiply: %w", err)
	}
	defer gated.Free()

	out, err := a.oProj.Forward(gated, m.b, m.s)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("o_proj: %w", err)
	}
	defer out.Free()

	// Post-attention conv. postState is the packed pair (attn|mlp), so only
	// its first half feeds this conv; the second half is the MLP window,
	// carried through unchanged for the post-MLP conv.
	postAttnIn, postMLPState, err := m.splitConvPair(postState)
	if err != nil {
		return nil, nil, nil, err
	}
	defer postAttnIn.Free()
	defer postMLPState.Free()

	postAttn, postAttnState, err := m.shortConv(out, lw.postAttnConv, postAttnIn, 1)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("post_attention_convolution: %w", err)
	}
	defer postAttn.Free()

	newKV, err := m.joinConvPair(newKVK, newKVV)
	if err != nil {
		return nil, nil, nil, err
	}
	newPost, err := m.joinConvPair(postAttnState, postMLPState)
	if err != nil {
		newKV.Free()
		return nil, nil, nil, err
	}
	return m.b.RetainArray(postAttn), newKV, newPost, nil
}

// splitConvPair splits a packed [1, kernel-1, 2*C] conv state into its two
// [1, kernel-1, C] halves.
func (m *Model) splitConvPair(packed tensor.Array) (tensor.Array, tensor.Array, error) {
	shape := packed.Shape()
	half := shape[2] / 2
	a, err := m.b.Slice(packed, []int{0, 0, 0}, []int{shape[0], shape[1], half}, []int{1, 1, 1}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv pair split a: %w", err)
	}
	b, err := m.b.Slice(packed, []int{0, 0, half}, []int{shape[0], shape[1], shape[2]}, []int{1, 1, 1}, m.s)
	if err != nil {
		a.Free()
		return nil, nil, fmt.Errorf("conv pair split b: %w", err)
	}
	return a, b, nil
}

// joinConvPair concatenates two conv states along the channel axis.
func (m *Model) joinConvPair(a, b tensor.Array) (tensor.Array, error) {
	if b == nil {
		return m.b.RetainArray(a), nil
	}
	return m.b.ConcatenateAxis([]tensor.Array{a, b}, -1, m.s)
}

// paddedMask builds the additive [1,1,1,kvLen] mask that excludes positions
// after pos (and, on a local layer, before pos-window+1).
func (m *Model) paddedMask(kvLen int, pos tensor.Array, isLocal bool) (tensor.Array, error) {
	rg, err := m.b.Arange(0, float64(kvLen), 1, tensor.Int32, m.s)
	if err != nil {
		return nil, fmt.Errorf("padded arange: %w", err)
	}
	defer rg.Free()
	posFlat, ferr := m.b.Reshape(pos, []int{1}, m.s)
	if ferr != nil {
		return nil, fmt.Errorf("padded pos reshape: %w", ferr)
	}
	defer posFlat.Free()
	le, err := mlx.LessEqual(rg.(*mlx.Array), posFlat.(*mlx.Array), m.s.(*mlx.Stream))
	if err != nil {
		return nil, fmt.Errorf("padded less-equal: %w", err)
	}
	defer le.Free()

	var live tensor.Array = le
	if window := localWindow(isLocal, m.cfg); window > 0 {
		// Also exclude positions older than the window.
		wArr, err := m.b.NewArrayFromInt32([]int32{int32(window - 1)}, []int{1})
		if err != nil {
			return nil, fmt.Errorf("padded window: %w", err)
		}
		defer wArr.Free()
		lo, err := m.b.Subtract(posFlat, wArr, m.s)
		if err != nil {
			return nil, fmt.Errorf("padded window lo: %w", err)
		}
		defer lo.Free()
		ge, err := mlx.LessEqual(lo.(*mlx.Array), rg.(*mlx.Array), m.s.(*mlx.Stream))
		if err != nil {
			return nil, fmt.Errorf("padded greater-equal: %w", err)
		}
		defer ge.Free()
		both, err := m.b.Multiply(le, ge, m.s)
		if err != nil {
			return nil, fmt.Errorf("padded window and: %w", err)
		}
		defer both.Free()
		live = both
	}

	zero, err := m.b.Zeros([]int{1, 1, 1, kvLen}, tensor.Float32, m.s)
	if err != nil {
		return nil, fmt.Errorf("padded zeros: %w", err)
	}
	defer zero.Free()
	neg, err := m.b.NewArrayFromFloat32([]float32{-1e9}, []int{1})
	if err != nil {
		return nil, fmt.Errorf("padded neg: %w", err)
	}
	defer neg.Free()
	live4, err := m.b.Reshape(live, []int{1, 1, 1, kvLen}, m.s)
	if err != nil {
		return nil, fmt.Errorf("padded reshape: %w", err)
	}
	defer live4.Free()

	// Convert the boolean liveness into an additive mask.
	neg4, err := m.b.Where(live4, zero, neg, m.s)
	if err != nil {
		return nil, fmt.Errorf("padded where: %w", err)
	}
	return neg4, nil
}

// relativeBiasTensorPos is relativeBias for the compiled path, where the
// query position is a tensor input rather than a Go int. The distance tables
// come from the step's shared stepTables.
func (m *Model) relativeBiasTensorPos(st *compiledState, a *attnWeights, lw *layerWeights, x tensor.Array) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	rel, err := a.relLinear.Forward(x, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("r_proj: %w", err)
	}
	defer rel.Free()

	rel, err = m.b.Reshape(rel, []int{1, 1, a.numHeads, cfg.DRel}, m.s)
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
		rel, err = o.logScale(rel, st.pos, cfg.LogScalingAlpha, cfg.LogScalingNFloor)
		if err != nil {
			return nil, fmt.Errorf("rel log scale: %w", err)
		}
		defer rel.Free()
	}

	logits, err := m.b.MatMul(rel, a.relProj, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel matmul: %w", err)
	}
	defer logits.Free()

	logits, err = m.b.TransposeAxes(logits, []int{0, 2, 1, 3}, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel transpose: %w", err)
	}
	defer logits.Free()

	gathered, err := m.b.TakeAlongAxis(logits, st.distIdx, 3, m.s)
	if err != nil {
		return nil, fmt.Errorf("distance gather: %w", err)
	}
	defer gathered.Free()
	return m.b.Multiply(gathered, st.distMask, m.s)
}
