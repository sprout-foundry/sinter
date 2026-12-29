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
	eps := float32(cfg.RMSNormEPS)
	boundary := cfg.isBlockBoundary(lw.index)

	// The depth attention kernels normalize their state input themselves;
	// the normalized residual is built only for a block boundary's snapshot
	// or when a kernel declines.
	var normedResidual tensor.Array
	residualNorm := func() (tensor.Array, error) {
		if normedResidual == nil {
			n, err := o.unweightedRMSNorm(blockResidual, eps, nil)
			if err != nil {
				return nil, fmt.Errorf("block residual norm: %w", err)
			}
			normedResidual = n
		}
		return normedResidual, nil
	}
	defer func() { freeArr(normedResidual) }()
	normedBlockAttention := func(query, blocks, x tensor.Array, normed func() (tensor.Array, error)) (tensor.Array, error) {
		if out, err := m.fusedBlockAttentionNorm(query, blocks, x, eps); err == nil {
			return out, nil
		}
		n, err := normed()
		if err != nil {
			return nil, err
		}
		return m.blockAttention(query, blocks, n)
	}

	attnIn := h
	var attnInOwned tensor.Array
	var qSrc, kSrc, vSrc tensor.Array
	var err error
	if lw.attentionInputQuery != nil {
		attnIn, err = normedBlockAttention(lw.attentionInputQuery, blocks, blockResidual, residualNorm)
		if err != nil {
			return nil, nil, fmt.Errorf("attention_input: %w", err)
		}
		attnInOwned = attnIn

		if lw.isLocal {
			qSrc, kSrc, vSrc = attnIn, attnIn, attnIn
		} else {
			qSrc, kSrc, vSrc, err = m.splitQueries(attnIn, st.rows)
			if err != nil {
				freeArr(attnInOwned)
				return nil, nil, err
			}
			defer qSrc.Free()
			defer kSrc.Free()
			defer vSrc.Free()
			if st.rows > 1 && messages != nil {
				// The message kernels read packed rows; a column slice of
				// several rows is strided.
				for _, src := range []*tensor.Array{&qSrc, &kSrc, &vSrc} {
					cp, cerr := m.o.packed(*src)
					if cerr != nil {
						return nil, nil, cerr
					}
					(*src).Free()
					*src = cp
				}
			}
		}
	} else {
		qSrc, kSrc, vSrc = attnIn, attnIn, attnIn
	}
	defer freeArr(attnInOwned)

	qIn, kIn, vIn := qSrc, kSrc, vSrc
	var qOwned, kOwned, vOwned tensor.Array
	var qkv tensor.Array
	if messages != nil && st.rows == 1 {
		qkv, err = m.messageGatesQKV(lw, [3]tensor.Array{qSrc, kSrc, vSrc}, messages)
		if err != nil {
			return nil, nil, err
		}
		defer freeArr(qkv)
		if qkv != nil {
			qOwned, kOwned, vOwned = qkvRow(m, qkv, 0), qkvRow(m, qkv, 1), qkvRow(m, qkv, 2)
			defer freeArrs([]tensor.Array{qOwned, kOwned, vOwned})
			if qOwned == nil || kOwned == nil || vOwned == nil {
				return nil, nil, fmt.Errorf("qkv message gate rows")
			}
			qIn, kIn, vIn = qOwned, kOwned, vOwned
		}
	}
	if messages != nil && qkv == nil {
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

	attnRes := blockResidual
	if boundary {
		attnRes = nil
	}
	attnOut, err := m.compiledAttention(st, lw, qIn, kIn, vIn, qkv, attnRes, slot)
	if err != nil {
		return nil, nil, err
	}
	defer attnOut.Free()

	// The attention conv folds the residual add on non-boundary layers. A
	// block boundary leaves the running residual alone and appends its
	// pre-attention state as a snapshot instead, so there the attention
	// output alone is the residual. Either way attnOut is the residual the
	// MLP and the post-MLP conv add to.
	residual := attnOut
	var newBlocks tensor.Array
	if boundary {
		snap, nerr := residualNorm()
		if nerr != nil {
			return nil, nil, nerr
		}
		if newBlocks, err = m.appendBlock(blocks, snap); err != nil {
			return nil, nil, err
		}
		blocks = newBlocks
	}

	var mlpNorm tensor.Array
	defer func() { freeArr(mlpNorm) }()
	mlpIn, err := normedBlockAttention(lw.mlpInputQuery, blocks, residual, func() (tensor.Array, error) {
		n, err := o.unweightedRMSNorm(residual, eps, nil)
		if err != nil {
			return nil, fmt.Errorf("mlp input norm: %w", err)
		}
		mlpNorm = n
		return n, nil
	})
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

	// One token's router kernel applies post_attention_layernorm itself and
	// hands the normalized row on to the experts.
	var normed, routerLogits tensor.Array
	if st.rows == 1 && scratchBarrier == nil {
		rw := lw.mlp.gate.W()
		if lw.mlp.gateBF16 != nil {
			rw = lw.mlp.gateBF16
		}
		routerLogits, normed, _ = m.routerNorm(rw, mlpIn, o.m.w.float32For(lw.postAttnNorm, mlpIn), eps)
	}
	defer freeArr(routerLogits)
	if normed == nil {
		if normed, err = o.rmsNorm(mlpIn, lw.postAttnNorm, eps); err != nil {
			return nil, nil, fmt.Errorf("post_attention_layernorm: %w", err)
		}
	}
	defer normed.Free()

	// The post-MLP conv adds the residual and emits the layer's output dtype.
	// For one token it also takes the experts' rows unsummed and does the
	// MoE's weighted sum itself.
	mlpWindow := st.convs[slot][3]
	kernel := lw.postMLPConv.Shape()[1]
	var mlpConv, newPostMLP tensor.Array
	if st.rows == 1 && scratchBarrier == nil {
		mix := expertMix{convWeight: lw.postMLPConv, state: mlpWindow, res: residual, kernel: kernel, dtype: m.dtype}
		mlpConv, newPostMLP, _ = m.moeOneTokenMix(lw.mlp, normed, routerLogits, mix)
	}
	if mlpConv == nil && st.rows == 1 && scratchBarrier == nil {
		if down, weights, merr := m.moeOneToken(lw.mlp, normed, routerLogits); merr == nil {
			mlpConv, newPostMLP, err = m.convStepMix(down, weights, lw.postMLPConv, mlpWindow, residual, kernel, m.dtype)
			down.Free()
			weights.Free()
		}
	}
	if mlpConv == nil {
		var mlpOut tensor.Array
		if mlpOut, err = m.moe(lw.mlp, normed); err != nil {
			return nil, nil, err
		}
		defer mlpOut.Free()
		if scratchBarrier != nil {
			scratchBarrier("mlp", mlpOut)
		}
		if st.rows > 1 {
			st.recordConvIn(slot, 3, mlpOut, m)
		}
		mlpConv, newPostMLP, err = m.postMLPConv(mlpOut, lw, mlpWindow, residual, st.rows)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("post_mlp_convolution: %w", err)
	}
	st.convs[slot][3] = newPostMLP

	// mlpConv is the layer output unless it needed a cast; the cast frees
	// it, otherwise the caller owns it.
	out := mlpConv
	if out.Dtype() != m.dtype {
		cast, cerr := m.b.AsType(out, m.dtype, m.s)
		out.Free()
		if cerr != nil {
			return nil, nil, fmt.Errorf("layer dtype cast: %w", cerr)
		}
		out = cast
	}

	return out, newBlocks, nil
}

// postMLPConv runs the post-MLP conv over mlpOut and adds the residual.
func (m *Model) postMLPConv(mlpOut tensor.Array, lw *layerWeights, window, residual tensor.Array, rows int) (tensor.Array, tensor.Array, error) {
	mlpConv, newPostMLP, err := m.convStepOut(mlpOut, lw.postMLPConv, window, residual, lw.postMLPConv.Shape()[1], m.dtype, nil)
	if err != nil {
		if mlpConv, newPostMLP, err = m.shortConv(mlpOut, lw.postMLPConv, window, rows, nil); err == nil {
			var sum tensor.Array
			if sum, err = m.b.Add(residual, mlpConv, m.s); err == nil {
				mlpConv.Free()
				mlpConv = sum
			}
		}
	}
	return mlpConv, newPostMLP, err
}

// compiledAttention is attention() against the fixed-capacity K/V buffers,
// updating the slot's k, v and post-attention conv windows in st:
// the new row is scattered in with Where(arange(cap) == pos), attention runs
// over the padded buffer under an additive mask, and the whole buffer is
// returned as the updated state.
func (m *Model) compiledAttention(st *compiledState, lw *layerWeights, qIn, kIn, vIn, qkv, res tensor.Array, slot int) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o
	a := lw.attn

	in, err := m.projectInputs(lw, qIn, kIn, vIn, qkv)
	if err != nil {
		return nil, err
	}
	defer in.free()
	q, k, v := in.q, in.k, in.v
	kNormed, vNormed := in.kNormed, in.vNormed

	var tau tensor.Array
	if !lw.isLocal {
		tau = st.tau
	}
	// The clip kernel writes [1, heads, rows, D] directly from the flat
	// [1, rows, heads*D] projection.
	q, err = m.scaleQ(q, a, lw, st.pos, tau, st.rows, []int{1, a.numHeads, st.rows, a.headDim})
	if err != nil {
		return nil, err
	}
	defer q.Free()
	if scratchBarrier != nil {
		scratchBarrier("proj", q, k, v, in.gate, in.rel, in.sink)
	}

	w := &st.convs[slot]
	if st.rows > 1 {
		st.recordConvIn(slot, 0, k, m)
		st.recordConvIn(slot, 1, v, m)
	}
	k, newKVK, err := m.keyValueConvRows(k, a.kConv, kNormed, w[0], lw, st.rows, nil)
	if err != nil {
		return nil, fmt.Errorf("k_sconv: %w", err)
	}
	defer k.Free()
	w[0] = newKVK
	v, newKVV, err := m.keyValueConvRows(v, a.vConv, vNormed, w[1], lw, st.rows, nil)
	if err != nil {
		return nil, fmt.Errorf("v_sconv: %w", err)
	}
	defer v.Free()
	w[1] = newKVV

	// The conv kernels return the projections as [1, rows, heads*headDim];
	// the clip and norm kernels read them row by row and write K L2-clipped
	// per head and V RMS-normalized as [1, heads, rows, headDim], the
	// layout attention and the ring writes use.
	kRows, err := flatToRows(k, a.numKVHeads, a.headDim, st.rows, m)
	if err != nil {
		return nil, fmt.Errorf("k rows: %w", err)
	}
	defer kRows.Free()
	vRows, err := flatToRows(v, a.numKVHeads, a.headDim, st.rows, m)
	if err != nil {
		return nil, fmt.Errorf("v rows: %w", err)
	}
	defer vRows.Free()
	// A single-row decode step writes in place, and the buffers are the
	// step's own inputs, retained so the state handed back owns them like a
	// scattered copy. Without test hooks the same kernel also clips K and
	// normalizes V on the way in.
	var kBuf, vBuf tensor.Array
	if st.rows == 1 && kvWriteInPlace && scratchKVHook == nil && scratchBarrier == nil {
		at := st.writeAt
		if lw.isLocal {
			at = st.ringWriteAt
		}
		norm := &kvNorm{thresh: float32(cfg.QKL2ClipThreshold), eps: float32(cfg.RMSNormEPS)}
		qAfter, err := m.writeKVRowInPlace(st.kBufs[slot], st.vBufs[slot], kRows, vRows, at, q, norm)
		if err != nil {
			return nil, fmt.Errorf("kv write: %w", err)
		}
		defer qAfter.Free()
		q = qAfter
		kBuf = mlx.RetainArray(st.kBufs[slot].(*mlx.Array))
		vBuf = mlx.RetainArray(st.vBufs[slot].(*mlx.Array))
	} else {
		hmShape := []int{1, a.numKVHeads, st.rows, a.headDim}
		kFlat, err := o.l2Clip(kRows, float32(cfg.QKL2ClipThreshold), hmShape)
		if err != nil {
			return nil, fmt.Errorf("k l2 clip: %w", err)
		}
		defer kFlat.Free()
		if scratchKVHook != nil {
			scratchKVHook(k, kRows, kFlat, v, in.kNormed)
		}
		if scratchBarrier != nil {
			scratchBarrier("conv", kFlat, v)
		}
		vFlat, err := o.unweightedRMSNorm(vRows, float32(cfg.RMSNormEPS), hmShape)
		if err != nil {
			return nil, fmt.Errorf("v norm: %w", err)
		}
		defer vFlat.Free()
		k, v = kFlat, vFlat

		if st.rows == 1 && kvWriteInPlace && !isKVQ8(st.kBufs[slot]) {
			at := st.writeAt
			if lw.isLocal {
				at = st.ringWriteAt
			}
			qAfter, err := m.writeKVRowInPlace(st.kBufs[slot], st.vBufs[slot], k, v, at, q, nil)
			if err != nil {
				return nil, fmt.Errorf("kv write: %w", err)
			}
			defer qAfter.Free()
			q = qAfter
			kBuf = mlx.RetainArray(st.kBufs[slot].(*mlx.Array))
			vBuf = mlx.RetainArray(st.vBufs[slot].(*mlx.Array))
		} else if kBuf, vBuf, err = m.scatterKV(st, lw, slot, k, v); err != nil {
			return nil, err
		}
	}
	st.kBufs[slot] = kBuf
	st.vBufs[slot] = vBuf

	var ctx tensor.Array
	gatedCtx := false
	if st.rows == 1 && decodeAttnKernel {
		band, idx, inRange, tau := st.fullBand, st.distIdx, st.distMask, st.tau
		if lw.isLocal {
			band, idx, inRange, tau = st.ringBand, st.ringDistIdx, st.ringOnes, o.scalar(1)
		}
		if tau != nil {
			ctx, _ = m.decodeAttention(q, kBuf, vBuf, in.sink, in.rel, a.relScale, tau, a.relProj, a.relProjRows, idx, inRange, band, in.gate, float32(cfg.RelL2ClipThreshold))
			gatedCtx = ctx != nil
		}
	}
	if ctx == nil {
		if ctx, err = m.attendWithBias(st, a, lw, in, q, kBuf, vBuf); err != nil {
			kBuf.Free()
			vBuf.Free()
			return nil, err
		}
	}
	defer ctx.Free()
	if scratchBarrier != nil {
		scratchBarrier("attn", ctx)
	}

	// [1, H, 1, D] -> [1, 1, H*D] without a transpose: same memory. With
	// several rows the heads axis must move behind the rows first.
	ctxRows := ctx
	if st.rows > 1 {
		ctxRows, err = m.b.TransposeAxes(ctx, []int{0, 2, 1, 3}, m.s)
		if err != nil {
			return nil, fmt.Errorf("attn transpose: %w", err)
		}
		defer ctxRows.Free()
	}
	merged, err := m.b.Reshape(ctxRows, []int{1, st.rows, a.numHeads * a.headDim}, m.s)
	if err != nil {
		return nil, fmt.Errorf("attn reshape: %w", err)
	}
	defer merged.Free()

	// The gate rounds exactly like the eager path's backend sigmoid; a
	// looser fp32 sigmoid drifted enough from it to flip near-tied tokens.
	gated := merged
	if !gatedCtx {
		sigm, serr := m.b.Sigmoid(in.gate, m.s)
		if serr != nil {
			return nil, fmt.Errorf("gate sigmoid: %w", serr)
		}
		defer sigm.Free()
		if gated, err = m.b.Multiply(merged, sigm, m.s); err != nil {
			return nil, fmt.Errorf("gate multiply: %w", err)
		}
		defer gated.Free()
	}

	// One row's output projection runs the attention conv on its output, as
	// convStep computes it.
	if st.rows == 1 && useMatvec4 && w[2] != nil && a.oProj.Bias() == nil {
		qw := a.oProj.QW()
		f := &matvecFusion{convState: w[2], convWeight: lw.postAttnConv, convRes: res}
		if out, state := m.matvec4Fused(qw, a.oProj.QScales(), a.oProj.QBiases(), a.oProj.QGroupSize(), a.oProj.QBits(), a.oProj.QMode(),
			gated, []int{1, 1, qw.Shape()[0]}, f); out != nil {
			w[2] = state
			return out, nil
		}
	}
	out, err := m.project(a.oProj, gated)
	if err != nil {
		return nil, fmt.Errorf("o_proj: %w", err)
	}
	defer out.Free()

	// With a residual the conv output already carries the layer's residual
	// add; without one (a block boundary) it is the plain conv.
	if st.rows > 1 {
		st.recordConvIn(slot, 2, out, m)
	}
	postAttn, postAttnState, err := m.convStep(out, lw.postAttnConv, w[2], res, lw.postAttnConv.Shape()[1], nil)
	if err != nil {
		if postAttn, postAttnState, err = m.shortConv(out, lw.postAttnConv, w[2], st.rows, nil); err == nil && res != nil {
			var sum tensor.Array
			if sum, err = m.b.Add(res, postAttn, m.s); err == nil {
				postAttn.Free()
				postAttn = sum
			}
		}
	}
	if err != nil {
		return nil, fmt.Errorf("post_attention_convolution: %w", err)
	}
	w[2] = postAttnState
	return postAttn, nil
}

// causalBand builds the additive [1,1,rows,kvLen] mask that excludes buffer
// positions after each query row's position. pos is the step's [rows]
// positions.
func (m *Model) causalBand(kvLen int, pos tensor.Array) (tensor.Array, error) {
	rg, err := m.b.Arange(0, float64(kvLen), 1, tensor.Int32, m.s)
	if err != nil {
		return nil, fmt.Errorf("causal arange: %w", err)
	}
	defer rg.Free()
	rows := pos.Size()
	posCol, err := m.b.Reshape(pos, []int{rows, 1}, m.s)
	if err != nil {
		return nil, fmt.Errorf("causal pos reshape: %w", err)
	}
	defer posCol.Free()
	live, err := mlx.LessEqual(rg.(*mlx.Array), posCol.(*mlx.Array), m.s.(*mlx.Stream))
	if err != nil {
		return nil, fmt.Errorf("causal less-equal: %w", err)
	}
	defer live.Free()
	return m.additiveMaskRows(live, kvLen, rows)
}

// additiveMaskRows turns a [rows, n] liveness mask into a [1,1,rows,n]
// additive one: 0 where live, -1e9 elsewhere.
func (m *Model) additiveMaskRows(live tensor.Array, n, rows int) (tensor.Array, error) {
	zero, err := m.b.Zeros([]int{1, 1, rows, n}, tensor.Float32, m.s)
	if err != nil {
		return nil, fmt.Errorf("mask zeros: %w", err)
	}
	defer zero.Free()
	neg, err := m.b.NewArrayFromFloat32([]float32{-1e9}, []int{1})
	if err != nil {
		return nil, fmt.Errorf("mask neg: %w", err)
	}
	defer neg.Free()
	live4, err := m.b.Reshape(live, []int{1, 1, rows, n}, m.s)
	if err != nil {
		return nil, fmt.Errorf("mask reshape: %w", err)
	}
	defer live4.Free()
	return m.b.Where(live4, zero, neg, m.s)
}

// additiveMask turns an [n] liveness mask into a [1,1,1,n] additive one:
// 0 where live, -1e9 elsewhere.
func (m *Model) additiveMask(live tensor.Array, n int) (tensor.Array, error) {
	return m.additiveMaskRows(live, n, 1)
}

// relativeBiasTensorPos is relativeBias for the compiled path, where the
// query position is a tensor input rather than a Go int. The distance tables
// come from the step's shared stepTables.
func (m *Model) relativeBiasTensorPos(st *compiledState, a *attnWeights, lw *layerWeights, relIn tensor.Array) (tensor.Array, error) {
	cfg := m.cfg
	o := m.o

	band := st.fullBand
	idx, inRange := st.distIdx, st.distMask
	tau := st.tau
	if lw.isLocal {
		band = st.ringBand
		idx, inRange = st.ringDistIdx, st.ringOnes
		tau = o.scalar(1)
	}
	if st.rows == 1 && tau != nil {
		if mask, err := m.relBias(relIn, a.relScale, tau, a.relProj, idx, inRange, band, float32(cfg.RelL2ClipThreshold)); err == nil {
			return mask, nil
		}
	}

	rel, err := m.b.Reshape(relIn, []int{1, st.rows, a.numHeads, cfg.DRel}, m.s)
	if err != nil {
		return nil, fmt.Errorf("rel reshape: %w", err)
	}
	defer rel.Free()

	if lw.isLocal {
		rel, err = o.l2ClipScaled(rel, a.relScale, float32(cfg.RelL2ClipThreshold), nil)
	} else {
		rel, err = o.l2ClipScaledTau(rel, a.relScale, st.tau, float32(cfg.RelL2ClipThreshold), nil)
	}
	if err != nil {
		return nil, fmt.Errorf("rel l2 clip: %w", err)
	}
	defer rel.Free()

	logits, err := m.b.MatMul(rel, m.w.float32For(a.relProj, rel), m.s)
	if err != nil {
		return nil, fmt.Errorf("rel matmul: %w", err)
	}
	defer logits.Free()

	// The gather kernel reads the bank row-major, [1, rows, H, R], and
	// writes [1, H, rows, N].
	if mask, err := m.biasGather(logits, idx, inRange, band); err == nil {
		return mask, nil
	}
	// Op form: gather per key column with the bank as [1, H, rows, R].
	if st.rows == 1 {
		logits, err = m.b.Reshape(logits, []int{1, a.numHeads, 1, logits.Shape()[len(logits.Shape())-1]}, m.s)
	} else {
		logits, err = m.b.TransposeAxes(logits, []int{0, 2, 1, 3}, m.s)
	}
	if err != nil {
		return nil, fmt.Errorf("rel reshape: %w", err)
	}
	defer logits.Free()

	// A ring slot's distance is always inside the bias bank; a full slot's
	// may not be, and those keys get no bias. The returned mask is the bias
	// with the band mask added: the gather kernel folds it in, the op form
	// adds it after.
	gathered, err := m.b.TakeAlongAxis(logits, idx, 3, m.s)
	if err != nil {
		return nil, fmt.Errorf("distance gather: %w", err)
	}
	defer gathered.Free()
	if !lw.isLocal {
		zeroed, zerr := m.b.Multiply(gathered, inRange, m.s)
		if zerr != nil {
			return nil, zerr
		}
		gathered.Free()
		gathered = zeroed
	}
	return m.b.Add(gathered, band, m.s)
}

// scatterKV writes the new row(s) into copies of the slot's fixed-capacity
// buffers. A full slot takes the rows contiguously at pos0. A ring slot
// writes one row at a time at its own residue, since consecutive rows may
// wrap the ring.
func (m *Model) scatterKV(st *compiledState, lw *layerWeights, slot int, k, v tensor.Array) (kBuf, vBuf tensor.Array, err error) {
	write := func(buf, row tensor.Array) (tensor.Array, error) {
		switch {
		case !lw.isLocal:
			return m.writeRow(buf, row, st.writeAt)
		case st.rows == 1:
			return m.writeRow(buf, row, st.ringWriteAt)
		default:
			return m.writeRingRows(buf, row, st.ringWriteAt, st.rows)
		}
	}
	if isKVQ8(st.kBufs[slot]) {
		return m.scatterKVQ8(st, slot, k, v)
	}
	cast := func(row, buf tensor.Array) (tensor.Array, error) {
		if row.Dtype() == buf.Dtype() {
			return m.b.RetainArray(row), nil
		}
		return m.b.AsType(row, buf.Dtype(), m.s)
	}
	if k, err = cast(k, st.kBufs[slot]); err != nil {
		return nil, nil, err
	}
	defer k.Free()
	if v, err = cast(v, st.vBufs[slot]); err != nil {
		return nil, nil, err
	}
	defer v.Free()
	if kBuf, err = write(st.kBufs[slot], k); err != nil {
		return nil, nil, fmt.Errorf("k scatter: %w", err)
	}
	if vBuf, err = write(st.vBufs[slot], v); err != nil {
		kBuf.Free()
		return nil, nil, fmt.Errorf("v scatter: %w", err)
	}
	return kBuf, vBuf, nil
}

// scatterKVQ8 is scatterKV for a full-attention slot in int8. It unpacks
// and repacks the whole buffer, which the one-row step's in-place write
// avoids; only multi-row steps come here. Repacking leaves the old rows'
// codes and scales as they were.
func (m *Model) scatterKVQ8(st *compiledState, slot int, k, v tensor.Array) (kBuf, vBuf tensor.Array, err error) {
	write := func(buf, rows tensor.Array) (tensor.Array, error) {
		full, err := m.dequantizeKVQ8(buf, tensor.Float32)
		if err != nil {
			return nil, err
		}
		defer full.Free()
		r, err := m.b.AsType(rows, tensor.Float32, m.s)
		if err != nil {
			return nil, err
		}
		defer r.Free()
		next, err := m.writeRow(full, r, st.writeAt)
		if err != nil {
			return nil, err
		}
		defer next.Free()
		return m.packKVQ8(next, kvBufPositions(buf), 0)
	}
	if kBuf, err = write(st.kBufs[slot], k); err != nil {
		return nil, nil, fmt.Errorf("k scatter: %w", err)
	}
	if vBuf, err = write(st.vBufs[slot], v); err != nil {
		kBuf.Free()
		return nil, nil, fmt.Errorf("v scatter: %w", err)
	}
	return kBuf, vBuf, nil
}

// writeRow writes a [1, heads, 1, dim] row into a K/V buffer at the sequence
// offset held in at. Only the row is written; the buffer is not rewritten.
func (m *Model) writeRow(buf, row, at tensor.Array) (tensor.Array, error) {
	return mlx.SliceUpdateDynamic(buf.(*mlx.Array), row.(*mlx.Array), at.(*mlx.Array), []int{2}, m.s.(*mlx.Stream))
}

// writeRingRows writes rows [1, H, rows, D] one at a time into a ring buffer
// at residues [rows], since consecutive residues may wrap the ring and a
// single contiguous update cannot express that.
func (m *Model) writeRingRows(buf, rows, residues tensor.Array, n int) (tensor.Array, error) {
	cur := buf
	for j := 0; j < n; j++ {
		rs := rows.Shape()
		row, err := m.b.Slice(rows, []int{0, 0, j, 0}, []int{1, rs[1], j + 1, rs[3]}, []int{1, 1, 1, 1}, m.s)
		if err != nil {
			if cur != buf {
				cur.Free()
			}
			return nil, err
		}
		at, err := m.b.Slice(residues, []int{j}, []int{j + 1}, []int{1}, m.s)
		if err != nil {
			row.Free()
			if cur != buf {
				cur.Free()
			}
			return nil, err
		}
		next, err := m.writeRow(cur, row, at)
		row.Free()
		at.Free()
		if err != nil {
			if cur != buf {
				cur.Free()
			}
			return nil, err
		}
		if cur != buf {
			cur.Free()
		}
		cur = next
	}
	return cur, nil
}

// flatToHeads reshapes a [1, 1, heads*headDim] projection to
// [1, heads, 1, headDim], which is the same memory order.
func flatToHeads(x tensor.Array, heads, headDim, rows int, m *Model) (tensor.Array, error) {
	if rows == 1 {
		return m.b.Reshape(x, []int{1, heads, 1, headDim}, m.s)
	}
	// [1, rows, heads, D] -> [1, heads, rows, D]: a transpose, not a reshape.
	byHead, err := m.b.Reshape(x, []int{1, rows, heads, headDim}, m.s)
	if err != nil {
		return nil, err
	}
	defer byHead.Free()
	return m.b.TransposeAxes(byHead, []int{0, 2, 1, 3}, m.s)
}

// flatToRows reshapes a [1, 1, heads*headDim] projection to
// [1, 1, heads, headDim], so a row kernel sees one head per row.
func flatToRows(x tensor.Array, heads, headDim, rows int, m *Model) (tensor.Array, error) {
	return m.b.Reshape(x, []int{1, rows, heads, headDim}, m.s)
}

// recordConvIn keeps x as the rows the slot's conv window w saw, for the
// verify path's rollback. The first recording allocates the slot's table.
func (st *compiledState) recordConvIn(slot, w int, x tensor.Array, m *Model) {
	if st.convIn == nil {
		st.convIn = make([]convWindows, len(st.kBufs))
	}
	// The layer frees x after its conv; the table keeps its own ref.
	st.convIn[slot][w] = m.b.RetainArray(x)
}

// attendRows is attend for several query rows: one sdpa per row over the
// same K/V buffers, each with that row's sink, like the one-row decode.
// The sink varies per row, so the per-head sinks argument fits only one row
// at a time; the alternative, an extra zero key carrying the sink in the
// mask, copies both K/V buffers once per layer visit.
// q [1,H,rows,D], k/v [1,H,L,D], mask [1,H,rows,L], sink [1,1,H].
func (m *Model) attendRows(q, k, v, mask, sink tensor.Array, heads int) (tensor.Array, error) {
	b, s := m.b, m.s
	rows := q.Shape()[2]
	qs, ms := q.Shape(), mask.Shape()
	ctxs := make([]tensor.Array, 0, rows)
	for j := 0; j < rows; j++ {
		qj, err := b.Slice(q, []int{0, 0, j, 0}, []int{qs[0], qs[1], j + 1, qs[3]}, []int{1, 1, 1, 1}, s)
		if err != nil {
			freeArrs(ctxs)
			return nil, fmt.Errorf("attend q row: %w", err)
		}
		mj, err := b.Slice(mask, []int{0, 0, j, 0}, []int{ms[0], ms[1], j + 1, ms[3]}, []int{1, 1, 1, 1}, s)
		if err != nil {
			qj.Free()
			freeArrs(ctxs)
			return nil, fmt.Errorf("attend mask row: %w", err)
		}
		sj, err := b.Slice(sink, []int{0, j, 0}, []int{1, j + 1, heads}, []int{1, 1, 1}, s)
		if err != nil {
			qj.Free()
			mj.Free()
			freeArrs(ctxs)
			return nil, fmt.Errorf("attend sink row: %w", err)
		}
		ctx, err := m.attend(qj, k, v, mj, sj)
		qj.Free()
		mj.Free()
		sj.Free()
		if err != nil {
			freeArrs(ctxs)
			return nil, err
		}
		ctxs = append(ctxs, ctx)
	}
	out, err := b.ConcatenateAxis(ctxs, 2, s)
	freeArrs(ctxs)
	if err != nil {
		return nil, fmt.Errorf("attend rows concat: %w", err)
	}
	return out, nil
}

func freeArrs(as []tensor.Array) {
	for _, a := range as {
		freeArr(a)
	}
}

// routeHook, when set, observes each MoE visit's expert ids (tests).
var routeHook func(idx tensor.Array)

// scratchVisitLimit bounds the visits scratchVisitHook observes (tests).
// clip (tests). Called inside the trace: retain only, read afterwards.
var scratchKVHook func(k, kRows, kFlat, v, kNormed tensor.Array)

// scratchAttnHook, when set, observes attention inputs and output (tests).
var scratchAttnHook func(q, kBuf, vBuf, mask, ctx, gate tensor.Array)

// scratchBarrier, when set, is told when a layer segment is complete with
// its outputs, so a test can evaluate them and time the segment (tests).
var scratchBarrier func(name string, arrs ...tensor.Array)

// messageGatesQKV runs a one-token layer's q, k and v message gates as one
// pair of kernels and returns the gated inputs stacked [1, 1, 3, H], or nil
// when the gates do not fit the fused kernels.
func (m *Model) messageGatesQKV(lw *layerWeights, xs [3]tensor.Array, messages tensor.Array) (tensor.Array, error) {
	ms := messages.Shape()
	if len(ms) != 4 || ms[0] != 1 || ms[1] != 1 || ms[2] < 3 {
		return nil, nil
	}
	slots, err := m.b.Slice(messages, []int{0, 0, 0, 0}, []int{1, 1, 3, ms[3]}, []int{1, 1, 1, 1}, m.s)
	if err != nil {
		return nil, err
	}
	defer slots.Free()
	gates := [3]*messageGateWeights{lw.qMessageGate, lw.kMessageGate, lw.vMessageGate}
	out, err := m.fusedMessageGates3(gates, xs, slots, float32(m.cfg.RMSNormEPS))
	if err != nil {
		return nil, nil
	}
	return out, nil
}

// qkvRow is row i of a [1, 1, 3, H] stack as [1, 1, H], or nil on error.
func qkvRow(m *Model, qkv tensor.Array, i int) tensor.Array {
	h := qkv.Shape()[3]
	row, err := m.b.Slice(qkv, []int{0, 0, i, 0}, []int{1, 1, i + 1, h}, []int{1, 1, 1, 1}, m.s)
	if err != nil {
		return nil
	}
	defer row.Free()
	out, err := m.b.Reshape(row, []int{1, 1, h}, m.s)
	if err != nil {
		return nil
	}
	return out
}

// attendWithBias is the attention of compiledAttention through the
// relative-bias mask and the backend's SDPA.
func (m *Model) attendWithBias(st *compiledState, a *attnWeights, lw *layerWeights, in *attnInputs, q, kBuf, vBuf tensor.Array) (tensor.Array, error) {
	// The attention ops take K/V in q's dtype.
	for _, buf := range []*tensor.Array{&kBuf, &vBuf} {
		if (*buf).Dtype() != q.Dtype() {
			var c tensor.Array
			var err error
			if isKVQ8(*buf) {
				c, err = m.dequantizeKVQ8(*buf, q.Dtype())
			} else {
				c, err = m.b.AsType(*buf, q.Dtype(), m.s)
			}
			if err != nil {
				return nil, err
			}
			defer c.Free()
			*buf = c
		}
	}
	// Attention over the padded buffer under the causal + window mask. The
	// bias is returned with the band mask already added.
	mask, err := m.relativeBiasTensorPos(st, a, lw, in.rel)
	if err != nil {
		return nil, fmt.Errorf("relative bias: %w", err)
	}
	defer mask.Free()

	var ctx tensor.Array
	if st.rows == 1 {
		// [1, 1, H] sinks and [1, H, 1, 1] are the same memory.
		sinks, err := m.reshapeSinks(in.sink, a.numHeads, 1)
		if err != nil {
			return nil, err
		}
		defer sinks.Free()
		ctx, err = m.attend(q, kBuf, vBuf, mask, sinks)
	} else {
		ctx, err = m.attendRows(q, kBuf, vBuf, mask, in.sink, a.numHeads)
	}
	if err != nil {
		return nil, fmt.Errorf("attend: %w", err)
	}
	if scratchAttnHook != nil {
		scratchAttnHook(q, kBuf, vBuf, mask, ctx, in.gate)
	}
	return ctx, nil
}
