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

	attnOut, err := m.compiledAttention(st, lw, qIn, kIn, vIn, slot)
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
		defer gated.Free()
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
	mlpWindow := st.convs[slot][3]
	mlpConv, newPostMLP, err := m.shortConv(mlpOut, lw.postMLPConv, mlpWindow, 1)
	if err != nil {
		return nil, nil, fmt.Errorf("post_mlp_convolution: %w", err)
	}
	defer mlpConv.Free()
	st.convs[slot][3] = newPostMLP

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

	return out, newBlocks, nil
}

// compiledAttention is attention() against the fixed-capacity K/V buffers,
// updating the slot's k, v and post-attention conv windows in st:
// the new row is scattered in with Where(arange(cap) == pos), attention runs
// over the padded buffer under an additive mask, and the whole buffer is
// returned as the updated state.
func (m *Model) compiledAttention(st *compiledState, lw *layerWeights, qIn, kIn, vIn tensor.Array, slot int) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o
	a := lw.attn

	in, err := m.projectInputs(lw, qIn, kIn, vIn)
	if err != nil {
		return nil, err
	}
	defer in.free()
	q, k, v := in.q, in.k, in.v
	kNormed, vNormed := in.kNormed, in.vNormed

	q, err = m.scaleQ(q, a, lw, st.pos, 1)
	if err != nil {
		return nil, err
	}
	defer q.Free()

	w := &st.convs[slot]
	k, newKVK, err := m.keyValueConv(k, a.kConv, kNormed, w[0], lw, 1)
	if err != nil {
		return nil, fmt.Errorf("k_sconv: %w", err)
	}
	defer k.Free()
	w[0] = newKVK
	v, newKVV, err := m.keyValueConv(v, a.vConv, vNormed, w[1], lw, 1)
	if err != nil {
		return nil, fmt.Errorf("v_sconv: %w", err)
	}
	defer v.Free()
	w[1] = newKVV

	q, err = toHeads(q, a.numHeads, a.headDim, m)
	if err != nil {
		return nil, fmt.Errorf("q heads: %w", err)
	}
	defer q.Free()
	k, err = toHeads(k, a.numKVHeads, a.headDim, m)
	if err != nil {
		return nil, fmt.Errorf("k heads: %w", err)
	}
	defer k.Free()
	vHeads, err := toHeads(v, a.numKVHeads, a.headDim, m)
	if err != nil {
		return nil, fmt.Errorf("v heads: %w", err)
	}
	defer vHeads.Free()

	k, err = o.l2Clip(k, float32(cfg.QKL2ClipThreshold))
	if err != nil {
		return nil, fmt.Errorf("k l2 clip: %w", err)
	}
	defer k.Free()
	vNormed2, err := o.unweightedRMSNorm(vHeads, float32(cfg.RMSNormEPS))
	if err != nil {
		return nil, fmt.Errorf("v norm: %w", err)
	}
	defer vNormed2.Free()

	// Scatter the new row into the fixed-capacity buffers.
	at, band := st.writeAt, st.fullBand
	if lw.isLocal {
		at, band = st.ringWriteAt, st.ringBand
	}
	kBuf, err := m.writeRow(st.kBufs[slot], k, at)
	if err != nil {
		return nil, fmt.Errorf("k scatter: %w", err)
	}
	vBuf, err := m.writeRow(st.vBufs[slot], vNormed2, at)
	if err != nil {
		kBuf.Free()
		return nil, fmt.Errorf("v scatter: %w", err)
	}
	st.kBufs[slot] = kBuf
	st.vBufs[slot] = vBuf

	// Attention over the padded buffer under the causal + window mask.
	bias, err := m.relativeBiasTensorPos(st, a, lw, in.rel)
	if err != nil {
		kBuf.Free()
		vBuf.Free()
		return nil, fmt.Errorf("relative bias: %w", err)
	}
	defer bias.Free()

	sinks, err := m.reshapeSinks(in.sink, a.numHeads, 1)
	if err != nil {
		return nil, err
	}
	defer sinks.Free()

	mask, err := m.b.Add(bias, band, m.s)
	if err != nil {
		return nil, fmt.Errorf("attention mask: %w", err)
	}
	defer mask.Free()
	ctx, err := m.attend(q, kBuf, vBuf, mask, sinks)
	if err != nil {
		return nil, fmt.Errorf("attend: %w", err)
	}
	defer ctx.Free()

	merged, err := m.b.TransposeAxes(ctx, []int{0, 2, 1, 3}, m.s)
	if err != nil {
		return nil, fmt.Errorf("attn transpose: %w", err)
	}
	defer merged.Free()
	merged, err = m.b.Reshape(merged, []int{1, 1, a.numHeads * a.headDim}, m.s)
	if err != nil {
		return nil, fmt.Errorf("attn reshape: %w", err)
	}
	defer merged.Free()

	gate, err := m.b.Sigmoid(in.gate, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate sigmoid: %w", err)
	}
	defer gate.Free()
	gated, err := m.b.Multiply(merged, gate, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate multiply: %w", err)
	}
	defer gated.Free()

	out, err := a.oProj.Forward(gated, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("o_proj: %w", err)
	}
	defer out.Free()

	postAttn, postAttnState, err := m.shortConv(out, lw.postAttnConv, w[2], 1)
	if err != nil {
		return nil, fmt.Errorf("post_attention_convolution: %w", err)
	}
	w[2] = postAttnState
	return postAttn, nil
}

// causalBand builds the additive [1,1,1,kvLen] mask that excludes buffer
// positions after pos.
func (m *Model) causalBand(kvLen int, pos tensor.Array) (tensor.Array, error) {
	rg, err := m.b.Arange(0, float64(kvLen), 1, tensor.Int32, m.s)
	if err != nil {
		return nil, fmt.Errorf("causal arange: %w", err)
	}
	defer rg.Free()
	posFlat, err := m.b.Reshape(pos, []int{1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("causal pos reshape: %w", err)
	}
	defer posFlat.Free()
	live, err := mlx.LessEqual(rg.(*mlx.Array), posFlat.(*mlx.Array), m.s.(*mlx.Stream))
	if err != nil {
		return nil, fmt.Errorf("causal less-equal: %w", err)
	}
	defer live.Free()
	return m.additiveMask(live, kvLen)
}

// additiveMask turns an [n] liveness mask into a [1,1,1,n] additive one:
// 0 where live, -1e9 elsewhere.
func (m *Model) additiveMask(live tensor.Array, n int) (tensor.Array, error) {
	zero, err := m.b.Zeros([]int{1, 1, 1, n}, tensor.Float32, m.s)
	if err != nil {
		return nil, fmt.Errorf("mask zeros: %w", err)
	}
	defer zero.Free()
	neg, err := m.b.NewArrayFromFloat32([]float32{-1e9}, []int{1})
	if err != nil {
		return nil, fmt.Errorf("mask neg: %w", err)
	}
	defer neg.Free()
	live4, err := m.b.Reshape(live, []int{1, 1, 1, n}, m.s)
	if err != nil {
		return nil, fmt.Errorf("mask reshape: %w", err)
	}
	defer live4.Free()
	return m.b.Where(live4, zero, neg, m.s)
}

// relativeBiasTensorPos is relativeBias for the compiled path, where the
// query position is a tensor input rather than a Go int. The distance tables
// come from the step's shared stepTables.
func (m *Model) relativeBiasTensorPos(st *compiledState, a *attnWeights, lw *layerWeights, relIn tensor.Array) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	rel, err := m.b.Reshape(relIn, []int{1, 1, a.numHeads, cfg.DRel}, m.s)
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

	// A ring slot's distance is always inside the bias bank; a full slot's
	// may not be, and those keys get no bias.
	if lw.isLocal {
		return m.b.TakeAlongAxis(logits, st.ringDistIdx, 3, m.s)
	}
	gathered, err := m.b.TakeAlongAxis(logits, st.distIdx, 3, m.s)
	if err != nil {
		return nil, fmt.Errorf("distance gather: %w", err)
	}
	defer gathered.Free()
	return m.b.Multiply(gathered, st.distMask, m.s)
}

// writeRow writes a [1, heads, 1, dim] row into a K/V buffer at the sequence
// offset held in at. Only the row is written; the buffer is not rewritten.
func (m *Model) writeRow(buf, row, at tensor.Array) (tensor.Array, error) {
	return mlx.SliceUpdateDynamic(buf.(*mlx.Array), row.(*mlx.Array), at.(*mlx.Array), []int{2}, m.s.(*mlx.Stream))
}
