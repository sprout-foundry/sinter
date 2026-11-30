//go:build darwin && arm64 && cgo

package lfm3

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledDecodeBody is the closure body: one full decode step over all
// layers with the per-layer state as explicit inputs/outputs. It runs
// exactly once (the trace); every later token replays the compiled graph.
// It must not read any array's concrete data — a forced evaluation inside
// the trace would bake placeholder values into the graph.
//
// Input layout: [ids, pos, state...], one array per conv layer and two per
// attention layer in layer order. Output layout: [state'..., logits].
func (m *Model) compiledDecodeBody(cd *compiledDecode, in []*mlx.Array) ([]*mlx.Array, error) {
	s, b := m.stream, m.backend

	ids := tensor.Array(in[0])
	pos := tensor.Array(in[1]) // [1] int32

	h, err := m.w.embed.Lookup(ids, b, s)
	if err != nil {
		return nil, fmt.Errorf("embedding lookup: %w", err)
	}
	h, err = b.SqueezeAxis(h, 2, s)
	if err != nil {
		return nil, fmt.Errorf("squeeze embedding: %w", err)
	}

	outputs := make([]*mlx.Array, 0, m.compiledOutputCount())
	stateIdx := 2
	for i := 0; i < m.cfg.NumLayers; i++ {
		out, upd, err := m.compiledLayer(h, i, pos, in[stateIdx:], cd)
		if err != nil {
			h.Free()
			for _, u := range outputs {
				u.Free()
			}
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		h.Free()
		h = out
		outputs = append(outputs, upd...)
		if m.cfg.LayerTypes[i] == "conv" {
			stateIdx++
		} else {
			stateIdx += 2
		}
	}

	normed, err := m.rmsNorm(h, m.w.embeddingNorm)
	h.Free()
	if err != nil {
		for _, u := range outputs {
			u.Free()
		}
		return nil, fmt.Errorf("final norm: %w", err)
	}
	defer normed.Free()
	logits, err := m.w.embed.Logits(normed, b, s)
	if err != nil {
		for _, u := range outputs {
			u.Free()
		}
		return nil, err
	}
	return append(outputs, logits.(*mlx.Array)), nil
}

// compiledLayer runs one decoder layer with explicit state I/O. stateIn
// holds this layer's state at its head: the conv window, or (K, V). The
// returned slice is the updated state in the same order.
func (m *Model) compiledLayer(h tensor.Array, layerIdx int, pos tensor.Array, stateIn []*mlx.Array, cd *compiledDecode) (tensor.Array, []*mlx.Array, error) {
	s, b := m.stream, m.backend
	lw := &m.w.layers[layerIdx]

	normed, err := m.rmsNorm(h, lw.operatorNorm)
	if err != nil {
		return nil, nil, fmt.Errorf("operator norm: %w", err)
	}
	defer normed.Free()

	var block tensor.Array
	var updates []*mlx.Array
	if m.cfg.LayerTypes[layerIdx] == "conv" {
		block, updates, err = m.compiledShortConv(normed, lw, stateIn[0])
	} else {
		block, updates, err = m.compiledAttention(normed, lw, layerIdx, pos, stateIn[0], stateIn[1], cd)
	}
	if err != nil {
		return nil, nil, err
	}
	defer block.Free()

	if lw.postOperatorNorm != nil {
		block, err = m.rmsNorm(block, lw.postOperatorNorm)
		if err != nil {
			return nil, nil, fmt.Errorf("post operator norm: %w", err)
		}
		defer block.Free()
	}
	residual, err := b.Add(h, block, s)
	if err != nil {
		return nil, nil, fmt.Errorf("residual: %w", err)
	}
	defer residual.Free()

	ffNormed, err := m.rmsNorm(residual, lw.ffnNorm)
	if err != nil {
		return nil, nil, fmt.Errorf("ffn norm: %w", err)
	}
	defer ffNormed.Free()
	ffOut, err := m.mlp(ffNormed, lw)
	if err != nil {
		return nil, nil, fmt.Errorf("mlp: %w", err)
	}
	defer ffOut.Free()

	if lw.postFfnNorm != nil {
		ffOut, err = m.rmsNorm(ffOut, lw.postFfnNorm)
		if err != nil {
			return nil, nil, fmt.Errorf("post ffn norm: %w", err)
		}
		defer ffOut.Free()
	}
	out, err := b.Add(residual, ffOut, s)
	if err != nil {
		return nil, nil, fmt.Errorf("ffn residual: %w", err)
	}
	return out, updates, nil
}

// compiledShortConv mirrors shortConv's decode shape (seqLen=1) with the
// conv window as an explicit input and the advanced window as the output.
// The window holds the last kernel-1 inputs, so the conv input is
// [window ‖ u] and the new window is [window[1:] ‖ u] — both fixed shapes.
func (m *Model) compiledShortConv(x tensor.Array, lw *layerWeights, window tensor.Array) (tensor.Array, []*mlx.Array, error) {
	s, b := m.stream, m.backend
	hidden := m.cfg.HiddenSize

	bcx, err := lw.inProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("in_proj: %w", err)
	}
	defer bcx.Free()

	bSlice, err := b.Slice(bcx, []int{0, 0, 0}, []int{1, 1, hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, nil, fmt.Errorf("slice B: %w", err)
	}
	defer bSlice.Free()
	cSlice, err := b.Slice(bcx, []int{0, 0, hidden}, []int{1, 1, 2 * hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, nil, fmt.Errorf("slice C: %w", err)
	}
	defer cSlice.Free()
	xSlice, err := b.Slice(bcx, []int{0, 0, 2 * hidden}, []int{1, 1, 3 * hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, nil, fmt.Errorf("slice x: %w", err)
	}
	defer xSlice.Free()

	u, err := b.Multiply(bSlice, xSlice, s)
	if err != nil {
		return nil, nil, fmt.Errorf("B*x: %w", err)
	}
	defer u.Free()

	convInput, err := b.ConcatenateAxis([]tensor.Array{window, u}, 1, s)
	if err != nil {
		return nil, nil, fmt.Errorf("concat conv input: %w", err)
	}
	defer convInput.Free()

	// New window: drop the oldest row, keep the newest kernel-1 rows.
	convInShape := convInput.Shape()
	newWindow, err := b.Slice(convInput, []int{0, 1, 0}, []int{1, convInShape[1], hidden}, []int{1, 1, 1}, s)
	if err != nil {
		return nil, nil, fmt.Errorf("slice conv window: %w", err)
	}

	// Depthwise conv: input [B, L, C], weight [C, k, 1], padding 0 because
	// convInput is already left-padded.
	convOut, err := b.Conv1D(convInput, lw.convWeight, 1, 0, 1, hidden, s)
	if err != nil {
		newWindow.Free()
		return nil, nil, fmt.Errorf("conv1d: %w", err)
	}
	defer convOut.Free()
	// Keep only this step's row (the last one).
	convOutShape := convOut.Shape()
	thisStep, err := b.Slice(convOut, []int{0, convOutShape[1] - 1, 0}, []int{1, convOutShape[1], hidden}, []int{1, 1, 1}, s)
	if err != nil {
		newWindow.Free()
		return nil, nil, fmt.Errorf("slice conv out: %w", err)
	}
	defer thisStep.Free()

	y, err := b.Multiply(cSlice, thisStep, s)
	if err != nil {
		newWindow.Free()
		return nil, nil, fmt.Errorf("C*conv: %w", err)
	}
	defer y.Free()
	out, err := lw.outProj.Forward(y, b, s)
	if err != nil {
		newWindow.Free()
		return nil, nil, fmt.Errorf("out_proj: %w", err)
	}
	return out, []*mlx.Array{newWindow.(*mlx.Array)}, nil
}

// compiledAttention mirrors attention's decode shape (seqLen=1) with the
// K/V buffers as explicit inputs and the updated buffers as outputs. The
// new token's row is scattered in-graph at pos. Full layers admit keys
// 0..pos; sliding layers add a lower bound so only the trailing window of
// keys is visible — the same keys the eager path reaches by slicing K/V.
func (m *Model) compiledAttention(x tensor.Array, lw *layerWeights, layerIdx int, pos tensor.Array, kBuf, vBuf tensor.Array, cd *compiledDecode) (tensor.Array, []*mlx.Array, error) {
	s, b := m.stream, m.backend
	cfg := m.cfg
	hd := cfg.HeadDim
	kvCap := cd.capacity

	q2d, err := lw.qProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("q proj: %w", err)
	}
	defer q2d.Free()
	k2d, err := lw.kProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("k proj: %w", err)
	}
	defer k2d.Free()
	v2d, err := lw.vProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("v proj: %w", err)
	}
	defer v2d.Free()

	qR, err := b.Reshape(q2d, []int{1, 1, cfg.NumHeads, hd}, s)
	if err != nil {
		return nil, nil, err
	}
	qN, err := llm.RMSNorm(qR, lw.qNorm, cfg.RMSNormEPS, b, s)
	qR.Free()
	if err != nil {
		return nil, nil, fmt.Errorf("q norm: %w", err)
	}
	defer qN.Free()
	kR, err := b.Reshape(k2d, []int{1, 1, cfg.NumKVHeads, hd}, s)
	if err != nil {
		return nil, nil, err
	}
	kN, err := llm.RMSNorm(kR, lw.kNorm, cfg.RMSNormEPS, b, s)
	kR.Free()
	if err != nil {
		return nil, nil, fmt.Errorf("k norm: %w", err)
	}
	defer kN.Free()
	vR, err := b.Reshape(v2d, []int{1, 1, cfg.NumKVHeads, hd}, s)
	if err != nil {
		return nil, nil, err
	}
	defer vR.Free()

	// [B, T, H, D] -> [B, H, T, D]
	qT, err := b.TransposeAxes(qN, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, nil, err
	}
	defer qT.Free()
	kT, err := b.TransposeAxes(kN, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, nil, err
	}
	defer kT.Free()
	vT, err := b.TransposeAxes(vR, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, nil, err
	}
	defer vT.Free()

	table := m.ropeFull
	if cfg.LayerTypes[layerIdx] == "sliding_attention" {
		table = m.ropeSlide
	}
	qRot, err := mlx.FastRoPEDynamic(qT.(*mlx.Array), hd, false, 0, 1.0, pos.(*mlx.Array), table.(*mlx.Array), cd.streamM)
	if err != nil {
		return nil, nil, fmt.Errorf("q rope: %w", err)
	}
	defer qRot.Free()
	kRot, err := mlx.FastRoPEDynamic(kT.(*mlx.Array), hd, false, 0, 1.0, pos.(*mlx.Array), table.(*mlx.Array), cd.streamM)
	if err != nil {
		return nil, nil, fmt.Errorf("k rope: %w", err)
	}
	defer kRot.Free()

	// In-graph scatter: buf' = Where(arange(C) == pos, row, buf). The
	// [C] predicate broadcasts over heads and head dim; the [1,Hkv,1,D] row
	// broadcasts over the capacity axis, writing exactly position pos.
	rg, err := b.Arange(0, float64(kvCap), 1, tensor.Int32, s)
	if err != nil {
		return nil, nil, fmt.Errorf("arange: %w", err)
	}
	defer rg.Free()
	eq, err := mlx.Equal(rg.(*mlx.Array), pos.(*mlx.Array), cd.streamM)
	if err != nil {
		return nil, nil, fmt.Errorf("equal: %w", err)
	}
	defer eq.Free()
	eq4, err := b.Reshape(eq, []int{1, 1, kvCap, 1}, s)
	if err != nil {
		return nil, nil, fmt.Errorf("reshape eq: %w", err)
	}
	defer eq4.Free()
	kUpd, err := b.Where(eq4, kRot, kBuf, s)
	if err != nil {
		return nil, nil, fmt.Errorf("k scatter: %w", err)
	}
	vUpd, err := b.Where(eq4, vT, vBuf, s)
	if err != nil {
		kUpd.Free()
		return nil, nil, fmt.Errorf("v scatter: %w", err)
	}
	// The updated buffers transfer to the caller only on success.
	keep := false
	defer func() {
		if !keep {
			kUpd.Free()
			vUpd.Free()
		}
	}()

	mask4, err := m.compiledMask(pos, rg, layerIdx, qRot.Dtype(), kvCap)
	if err != nil {
		return nil, nil, err
	}
	defer mask4.Free()

	scale := float32(1.0 / math.Sqrt(float64(hd)))
	ctx, err := b.FastScaledDotProductAttention(qRot, kUpd, vUpd, scale, "array", mask4, nil, s)
	if err != nil {
		return nil, nil, fmt.Errorf("attention: %w", err)
	}
	defer ctx.Free()

	ctxT, err := b.TransposeAxes(ctx, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, nil, err
	}
	defer ctxT.Free()
	if lw.gateProj != nil {
		g, err := lw.gateProj.Forward(x, b, s)
		if err != nil {
			return nil, nil, fmt.Errorf("gate proj: %w", err)
		}
		defer g.Free()
		gs, err := b.Sigmoid(g, s)
		if err != nil {
			return nil, nil, fmt.Errorf("gate sigmoid: %w", err)
		}
		defer gs.Free()
		gate, err := b.Reshape(gs, []int{1, 1, cfg.NumHeads, 1}, s)
		if err != nil {
			return nil, nil, err
		}
		defer gate.Free()
		gated, err := b.Multiply(ctxT, gate, s)
		if err != nil {
			return nil, nil, fmt.Errorf("gate multiply: %w", err)
		}
		defer gated.Free()
		ctxT = gated
	}
	ctxFlat, err := b.Reshape(ctxT, []int{1, 1, cfg.NumHeads * hd}, s)
	if err != nil {
		return nil, nil, err
	}
	defer ctxFlat.Free()
	out, err := lw.oProj.Forward(ctxFlat, b, s)
	if err != nil {
		return nil, nil, err
	}
	keep = true
	return out, []*mlx.Array{kUpd.(*mlx.Array), vUpd.(*mlx.Array)}, nil
}

// compiledMask builds the additive [1,1,1,cap] attention mask for a decode
// step at pos. Full layers admit keys 0..pos. Sliding layers also require
// key >= pos-window+1; the two bounds are combined additively because
// -inf + -inf is still -inf and 0 + 0 is still 0, so no logical AND is
// needed. The mask is cast to dtype so SDPA's additive-mask promotion
// matches the eager path's bf16 attention.
func (m *Model) compiledMask(pos, rg tensor.Array, layerIdx int, dtype tensor.Dtype, kvCap int) (tensor.Array, error) {
	s, b := m.stream, m.backend

	zero, err := b.NewArrayFromFloat32([]float32{0}, []int{1})
	if err != nil {
		return nil, fmt.Errorf("zero: %w", err)
	}
	defer zero.Free()
	negInf, err := b.NewArrayFromFloat32([]float32{float32(math.Inf(-1))}, []int{1})
	if err != nil {
		return nil, fmt.Errorf("negInf: %w", err)
	}
	defer negInf.Free()

	le, err := mlx.LessEqual(rg.(*mlx.Array), pos.(*mlx.Array), s.(*mlx.Stream))
	if err != nil {
		return nil, fmt.Errorf("less_equal: %w", err)
	}
	defer le.Free()
	maskVals, err := b.Where(le, zero, negInf, s)
	if err != nil {
		return nil, fmt.Errorf("where mask: %w", err)
	}
	defer maskVals.Free()

	if window := m.cfg.SlidingWindow; m.cfg.LayerTypes[layerIdx] == "sliding_attention" && window > 0 {
		// lo = pos - (window-1); keys below lo are out of the window. All
		// three operands are int32 so no dtype promotion is involved.
		winM1, err := b.NewArrayFromInt32([]int32{int32(window - 1)}, []int{1})
		if err != nil {
			return nil, fmt.Errorf("window const: %w", err)
		}
		defer winM1.Free()
		lo, err := b.Subtract(pos.(*mlx.Array), winM1, s)
		if err != nil {
			return nil, fmt.Errorf("window lo: %w", err)
		}
		defer lo.Free()
		ge, err := mlx.LessEqual(lo.(*mlx.Array), rg.(*mlx.Array), s.(*mlx.Stream))
		if err != nil {
			return nil, fmt.Errorf("window less_equal: %w", err)
		}
		defer ge.Free()
		lowerMask, err := b.Where(ge, zero, negInf, s)
		if err != nil {
			return nil, fmt.Errorf("where window mask: %w", err)
		}
		defer lowerMask.Free()
		maskVals, err = b.Add(maskVals, lowerMask, s)
		if err != nil {
			return nil, fmt.Errorf("add masks: %w", err)
		}
		defer maskVals.Free()
	}

	maskCast, err := b.AsType(maskVals, dtype, s)
	if err != nil {
		return nil, fmt.Errorf("mask cast: %w", err)
	}
	defer maskCast.Free()
	return b.Reshape(maskCast, []int{1, 1, 1, kvCap}, s)
}
