//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// gatedDeltaNet is the linear-attention block: a depthwise conv over the
// mixed qkv, then the gated delta-rule recurrence with a fixed-size state.
//
//	mixed = in_proj_qkv(x)                    [B, S, key_dim*2 + value_dim]
//	z     = in_proj_z(x)                      [B, S, value_dim]
//	b     = in_proj_b(x), a = in_proj_a(x)    [B, S, Hv]
//	q, k, v = split(silu(conv1d([conv_state; mixed])))
//	q = rms_norm(q) / dk, k = rms_norm(k) / sqrt(dk)
//	beta = sigmoid(b), g = exp(-exp(A_log) * softplus(a + dt_bias))
//	y, state = delta_rule(q, k, v, g, beta, state)
//	out = out_proj(rms_norm(y) * sigmoid(z))
type gatedDeltaNet struct {
	inProj  *llm.Linear // [hidden, convDim + valueDim + 2*numV], the four input projections merged
	outProj *llm.Linear // [value_dim, hidden]
	conv1d  tensor.Array
	norm    tensor.Array // [dv] gated output RMSNorm

	ALog   tensor.Array // [Hv] log decay
	DTBias tensor.Array // [Hv] decay bias

	keyDim, valueDim int
	numK, numV       int
	dk, dv           int
	convDim, convK   int
}

func newGatedDeltaNet(cfg *Config) *gatedDeltaNet {
	keyDim := cfg.LinearNumKeyHeads * cfg.LinearKeyHeadDim
	valueDim := cfg.LinearNumValueHeads * cfg.LinearValueHeadDim
	return &gatedDeltaNet{
		keyDim:   keyDim,
		valueDim: valueDim,
		numK:     cfg.LinearNumKeyHeads,
		numV:     cfg.LinearNumValueHeads,
		dk:       cfg.LinearKeyHeadDim,
		dv:       cfg.LinearValueHeadDim,
		convDim:  keyDim*2 + valueDim,
		convK:    cfg.LinearConvKernelDim,
	}
}

func (g *gatedDeltaNet) free() {
	for _, l := range []*llm.Linear{g.inProj, g.outProj} {
		if l != nil {
			l.Free()
		}
	}
	for _, a := range []tensor.Array{g.conv1d, g.norm, g.ALog, g.DTBias} {
		freeArr(a)
	}
}

// loadWeights reads the linear_attn.* tensors under name (the full
// "…layers.N.linear_attn" prefix) and merges the four input projections.
func (g *gatedDeltaNet) loadWeights(ld *loader, name string) error {
	b, s := ld.b, ld.s
	load := func(suffix string) (*llm.Linear, error) {
		return ld.linear(name + suffix)
	}
	qkv, err := load(".in_proj_qkv")
	if err != nil {
		return fmt.Errorf("in_proj_qkv: %w", err)
	}
	z, err := load(".in_proj_z")
	if err != nil {
		return fmt.Errorf("in_proj_z: %w", err)
	}
	bias, err := load(".in_proj_b")
	if err != nil {
		return fmt.Errorf("in_proj_b: %w", err)
	}
	a, err := load(".in_proj_a")
	if err != nil {
		return fmt.Errorf("in_proj_a: %w", err)
	}
	merged, err := llm.MergeLinears(b, s, qkv, z, bias, a)
	if err != nil {
		for _, l := range []*llm.Linear{qkv, z, bias, a} {
			l.Free()
		}
		return fmt.Errorf("merge in_proj: %w", err)
	}
	g.inProj = merged

	if g.outProj, err = load(".out_proj"); err != nil {
		return fmt.Errorf("out_proj: %w", err)
	}

	// MLX layout is [conv_dim, kernel, 1]; torch (raw HF) is [conv_dim, 1, kernel].
	if g.conv1d, err = ld.plain(name + ".conv1d"); err != nil {
		return fmt.Errorf("conv1d: %w", err)
	}
	if shape := g.conv1d.Shape(); len(shape) == 3 && shape[1] == 1 && shape[2] > 1 {
		convT, terr := b.TransposeAxes(g.conv1d, []int{0, 2, 1}, s)
		if terr != nil {
			return fmt.Errorf("transpose conv1d: %w", terr)
		}
		g.conv1d.Free()
		g.conv1d = convT
	}

	// linear_attn.norm is stored as used, unlike the other additive norms.
	if g.norm, err = ld.plain(name + ".norm"); err != nil {
		return fmt.Errorf("norm: %w", err)
	}
	if g.ALog, err = ld.sf.Get(name+".A_log", b, s); err != nil {
		return fmt.Errorf("A_log: %w", err)
	}
	if g.DTBias, err = ld.sf.Get(name+".dt_bias", b, s); err != nil {
		return fmt.Errorf("dt_bias: %w", err)
	}
	return nil
}

// sliceLast splits the last axis of a [.., n] tensor into [from, to) ranges.
// Constant-bounded slices keep the output shape static.
func sliceLast(b tensor.Backend, s tensor.Stream, x tensor.Array, from, to int) (tensor.Array, error) {
	shape := x.Shape()
	start := make([]int, len(shape))
	stop := append([]int{}, shape...)
	strides := make([]int, len(shape))
	for i := range strides {
		strides[i] = 1
	}
	start[len(shape)-1] = from
	stop[len(shape)-1] = to
	return b.Slice(x, start, stop, strides, s)
}

// forward runs the block over x [B, S, hidden] and returns [B, S, hidden].
// cache holds the recurrent state and the trailing conv rows for slot.
func (g *gatedDeltaNet) forward(x tensor.Array, cache *llm.KVCache, slot int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	shape := x.Shape()
	B, S := shape[0], shape[1]

	all, err := g.inProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("in_proj: %w", err)
	}
	defer all.Free()
	zFrom := g.convDim
	bFrom := zFrom + g.valueDim
	aFrom := bFrom + g.numV
	mixed, err := sliceLast(b, s, all, 0, zFrom)
	if err != nil {
		return nil, err
	}
	defer mixed.Free()
	z, err := sliceLast(b, s, all, zFrom, bFrom)
	if err != nil {
		return nil, err
	}
	defer z.Free()
	bOut, err := sliceLast(b, s, all, bFrom, aFrom)
	if err != nil {
		return nil, err
	}
	defer bOut.Free()
	a, err := sliceLast(b, s, all, aFrom, aFrom+g.numV)
	if err != nil {
		return nil, err
	}
	defer a.Free()

	var state, convState tensor.Array
	if cache != nil {
		if state, convState, err = cache.GetState(slot); err != nil {
			return nil, err
		}
	}
	convInput, err := concatHistory(b, s, convState, mixed, B, S, g.convK-1, g.convDim)
	if err != nil {
		return nil, err
	}
	defer convInput.Free()

	convOut, err := b.Conv1D(convInput, g.conv1d, 1, 0, 1, g.convDim, s)
	if err != nil {
		return nil, fmt.Errorf("conv1d: %w", err)
	}
	defer convOut.Free()
	convAct, err := llm.SiLU(convOut, b, s)
	if err != nil {
		return nil, err
	}
	defer convAct.Free()

	parts, err := b.SplitAxis(convAct, []int{g.keyDim, 2 * g.keyDim}, 2, s)
	if err != nil {
		return nil, fmt.Errorf("conv split: %w", err)
	}
	defer func() { freeAll(parts) }()
	if len(parts) != 3 {
		return nil, fmt.Errorf("conv split: got %d parts", len(parts))
	}
	q, err := reshapeHeads(b, s, parts[0], B, S, g.numK, g.dk)
	if err != nil {
		return nil, err
	}
	defer q.Free()
	k, err := reshapeHeads(b, s, parts[1], B, S, g.numK, g.dk)
	if err != nil {
		return nil, err
	}
	defer k.Free()
	v, err := reshapeHeads(b, s, parts[2], B, S, g.numV, g.dv)
	if err != nil {
		return nil, err
	}
	defer v.Free()

	invScale := 1.0 / math.Sqrt(float64(g.dk))
	// The reference adds eps to sum(x^2); FastRMSNorm adds it to mean(x^2),
	// so the eps shrinks by the scale squared. The readout scale folds into q.
	rmsEps := float32(1e-6 * invScale * invScale)
	qNorm, err := scaleRMSNorm(q, float32(invScale*invScale), rmsEps, b, s)
	if err != nil {
		return nil, err
	}
	defer qNorm.Free()
	kNorm, err := scaleRMSNorm(k, float32(invScale), rmsEps, b, s)
	if err != nil {
		return nil, err
	}
	defer kNorm.Free()

	beta, err := b.Sigmoid(bOut, s)
	if err != nil {
		return nil, err
	}
	defer beta.Free()
	decay, err := decayGate(g.ALog, a, g.DTBias, b, s)
	if err != nil {
		return nil, err
	}
	defer decay.Free()

	y, newState, err := gatedDeltaUpdate(qNorm, kNorm, v, decay, beta, state, b, s)
	if err != nil {
		return nil, err
	}
	if cache != nil {
		convTail, terr := tailRows(b, s, convInput, B, g.convK-1, g.convDim)
		if terr != nil {
			y.Free()
			newState.Free()
			return nil, terr
		}
		if err := cache.StoreState(slot, newState, convTail); err != nil {
			convTail.Free()
			newState.Free()
			y.Free()
			return nil, err
		}
	} else {
		newState.Free()
	}

	zHeads, err := reshapeHeads(b, s, z, B, S, g.numV, g.dv)
	if err != nil {
		y.Free()
		return nil, err
	}
	defer zHeads.Free()
	out, err := rmsNormGated(y, zHeads, g.norm, b, s)
	if err != nil {
		y.Free()
		return nil, err
	}
	defer out.Free()
	y.Free()

	outFlat, err := b.Reshape(out, []int{B, S, g.valueDim}, s)
	if err != nil {
		return nil, err
	}
	defer outFlat.Free()
	return g.outProj.Forward(outFlat, b, s)
}

// concatHistory prefixes x [B, S, width] with its `hist` cached rows, zero
// padded when there is no cache yet. Returns [B, hist+S, width].
func concatHistory(b tensor.Backend, s tensor.Stream, hist, x tensor.Array, B, S, hist_, width int) (tensor.Array, error) {
	var err error
	if hist == nil {
		if hist, err = b.Zeros([]int{B, hist_, width}, x.Dtype(), s); err != nil {
			return nil, err
		}
		defer hist.Free()
	}
	return b.ConcatenateAxis([]tensor.Array{hist, x}, 1, s)
}

// tailRows keeps the last n rows of x [B, T, width], for the next conv window.
func tailRows(b tensor.Backend, s tensor.Stream, x tensor.Array, B, n, width int) (tensor.Array, error) {
	T := x.Shape()[1]
	return b.Slice(x, []int{0, T - n, 0}, []int{B, T, width}, []int{1, 1, 1}, s)
}

// reshapeHeads splits the last axis of a [B, S, H*D] tensor into heads.
func reshapeHeads(b tensor.Backend, s tensor.Stream, x tensor.Array, B, S, H, D int) (tensor.Array, error) {
	return b.Reshape(x, []int{B, S, H, D}, s)
}

// scaleRMSNorm is rms_norm with no weight, scaled by a scalar. The DeltaNet
// q/k normalization normalizes over the head dim, then scales per head.
func scaleRMSNorm(x tensor.Array, scale, eps float32, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	n, err := llm.RMSNorm(x, nil, eps, b, s)
	if err != nil {
		return nil, err
	}
	defer n.Free()
	// The scalar takes n's dtype: a wider scalar would promote the product.
	scalar, err := b.NewArrayFromFloat32([]float32{scale}, []int{1})
	if err != nil {
		return nil, err
	}
	defer scalar.Free()
	if scalar.Dtype() != n.Dtype() {
		cast, err := b.AsType(scalar, n.Dtype(), s)
		if err != nil {
			return nil, err
		}
		defer cast.Free()
		return b.Multiply(n, cast, s)
	}
	return b.Multiply(n, scalar, s)
}

// decayGate computes g = exp(-exp(A_log) * softplus(a + dt_bias)) in fp32.
func decayGate(aLog, a, dtBias tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	if b.Available() {
		if g, err := fusedComputeG(aLog, a, dtBias, b, s); err == nil {
			return g, nil
		}
	}
	aF32, err := b.AsType(a, tensor.Float32, s)
	if err != nil {
		return nil, err
	}
	defer aF32.Free()
	aLogF32, err := b.AsType(aLog, tensor.Float32, s)
	if err != nil {
		return nil, err
	}
	defer aLogF32.Free()
	dtF32, err := b.AsType(dtBias, tensor.Float32, s)
	if err != nil {
		return nil, err
	}
	defer dtF32.Free()
	added, err := b.Add(aF32, dtF32, s)
	if err != nil {
		return nil, err
	}
	defer added.Free()
	sp, err := llm.Softplus(added, b, s)
	if err != nil {
		return nil, err
	}
	defer sp.Free()
	expA, err := b.Exp(aLogF32, s)
	if err != nil {
		return nil, err
	}
	defer expA.Free()
	mul, err := b.Multiply(expA, sp, s)
	if err != nil {
		return nil, err
	}
	defer mul.Free()
	neg, err := b.Negative(mul, s)
	if err != nil {
		return nil, err
	}
	defer neg.Free()
	return b.Exp(neg, s)
}

// rmsNormGated is rms_norm(y, w) * sigmoid(z) in fp32, cast back to y's dtype.
// y and z are [B, S, Hv, Dv]; w is [Dv] and broadcasts over heads.
func rmsNormGated(y, z, w tensor.Array, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	normed, err := b.FastRMSNorm(y, w, 1e-6, s)
	if err != nil {
		return nil, fmt.Errorf("rms_norm: %w", err)
	}
	defer normed.Free()
	zF32, err := b.AsType(z, tensor.Float32, s)
	if err != nil {
		return nil, err
	}
	defer zF32.Free()
	gate, err := b.Sigmoid(zF32, s)
	if err != nil {
		return nil, err
	}
	defer gate.Free()
	nF32, err := b.AsType(normed, tensor.Float32, s)
	if err != nil {
		return nil, err
	}
	defer nF32.Free()
	prod, err := b.Multiply(gate, nF32, s)
	if err != nil {
		return nil, err
	}
	defer prod.Free()
	return b.AsType(prod, y.Dtype(), s)
}
