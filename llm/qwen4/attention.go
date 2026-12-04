//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen4

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// fullAttention is the gated-attention block of the full-attention layers:
//
//	q, gate = split(reshape(q_proj(x), [B, S, H, 2*head_dim]), last axis)
//	q = rope(q_norm(q)); k = rope(k_norm(k_proj(x))); v = v_proj(x)
//	out = o_proj(sdp(q, k, v) * sigmoid(gate))
//
// RoPE rotates only partial_rotary_factor of the head dim. While the cached
// context fits the indexer budget the reference attends densely, so this
// block needs no sparse selection for contexts up to that budget.
type fullAttention struct {
	// mropeCos/mropeSin are set only for a prefill whose prompt has images.
	mropeCos, mropeSin         tensor.Array
	qProj, kProj, vProj, oProj *llm.Linear
	qNorm, kNorm               tensor.Array // [head_dim]

	heads, kvHeads, headDim int
	ropeDims                int
	ropeTheta               float64
	eps                     float32
}

func newFullAttention(cfg *Config) *fullAttention {
	return &fullAttention{
		heads:     cfg.NumAttentionHead,
		kvHeads:   cfg.NumKVHeads,
		headDim:   cfg.HeadDim,
		ropeDims:  int(float64(cfg.HeadDim) * float64(cfg.RopeParameters.PartialRotaryFactor)),
		ropeTheta: cfg.RopeParameters.RopeTheta,
		eps:       float32(cfg.RMSNormEPS),
	}
}

func (a *fullAttention) loadWeights(ld *loader, name string) error {
	load := func(suffix string) (*llm.Linear, error) {
		return ld.linear(name + suffix)
	}
	var err error
	if a.qProj, err = load(".q_proj"); err != nil {
		return fmt.Errorf("q_proj: %w", err)
	}
	if a.kProj, err = load(".k_proj"); err != nil {
		return fmt.Errorf("k_proj: %w", err)
	}
	if a.vProj, err = load(".v_proj"); err != nil {
		return fmt.Errorf("v_proj: %w", err)
	}
	if a.oProj, err = load(".o_proj"); err != nil {
		return fmt.Errorf("o_proj: %w", err)
	}
	if a.qNorm, err = ld.norm(name + ".q_norm"); err != nil {
		return fmt.Errorf("q_norm: %w", err)
	}
	if a.kNorm, err = ld.norm(name + ".k_norm"); err != nil {
		return fmt.Errorf("k_norm: %w", err)
	}
	return nil
}

func (a *fullAttention) free() {
	for _, l := range []*llm.Linear{a.qProj, a.kProj, a.vProj, a.oProj} {
		if l != nil {
			l.Free()
		}
	}
	freeArr(a.qNorm)
	freeArr(a.kNorm)
}

// forward attends over the new tokens and the cached context in slot.
// x is [B, S, hidden]; the result has the same shape.
func (a *fullAttention) forward(x tensor.Array, cache *llm.KVCache, slot, startPos int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	shape := x.Shape()
	B, S := shape[0], shape[1]
	outDim := a.heads * a.headDim

	// q_proj carries the output gate in the second half of each head's block.
	qFull, err := a.qProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("q proj: %w", err)
	}
	defer qFull.Free()
	qFull4, err := b.Reshape(qFull, []int{B, S, a.heads, 2 * a.headDim}, s)
	if err != nil {
		return nil, err
	}
	defer qFull4.Free()
	q2, err := b.Slice(qFull4, []int{0, 0, 0, 0}, []int{B, S, a.heads, a.headDim}, []int{1, 1, 1, 1}, s)
	if err != nil {
		return nil, err
	}
	defer q2.Free()
	gate4, err := b.Slice(qFull4, []int{0, 0, 0, a.headDim}, []int{B, S, a.heads, 2 * a.headDim}, []int{1, 1, 1, 1}, s)
	if err != nil {
		return nil, err
	}
	defer gate4.Free()
	qGate, err := b.Reshape(gate4, []int{B, S, outDim}, s)
	if err != nil {
		return nil, err
	}
	defer qGate.Free()

	k2, err := a.kProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("k proj: %w", err)
	}
	defer k2.Free()
	v2, err := a.vProj.Forward(x, b, s)
	if err != nil {
		return nil, fmt.Errorf("v proj: %w", err)
	}
	defer v2.Free()

	qH, err := b.Reshape(q2, []int{B, S, a.heads, a.headDim}, s)
	if err != nil {
		return nil, err
	}
	defer qH.Free()
	kH, err := b.Reshape(k2, []int{B, S, a.kvHeads, a.headDim}, s)
	if err != nil {
		return nil, err
	}
	defer kH.Free()
	vH, err := b.Reshape(v2, []int{B, S, a.kvHeads, a.headDim}, s)
	if err != nil {
		return nil, err
	}
	defer vH.Free()

	qN, err := b.FastRMSNorm(qH, a.qNorm, a.eps, s)
	if err != nil {
		return nil, fmt.Errorf("q norm: %w", err)
	}
	defer qN.Free()
	kN, err := b.FastRMSNorm(kH, a.kNorm, a.eps, s)
	if err != nil {
		return nil, fmt.Errorf("k norm: %w", err)
	}
	defer kN.Free()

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
	vT, err := b.TransposeAxes(vH, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer vT.Free()

	var qR, kR tensor.Array
	if a.mropeCos != nil {
		// Image prefill: positions are 3-D, so rotate by the per-token tables.
		qR, err = llm.ApplyMRoPE(qT, a.mropeCos, a.mropeSin, a.ropeDims, b, s)
		if err != nil {
			return nil, fmt.Errorf("q mrope: %w", err)
		}
		kR, err = llm.ApplyMRoPE(kT, a.mropeCos, a.mropeSin, a.ropeDims, b, s)
		if err != nil {
			qR.Free()
			return nil, fmt.Errorf("k mrope: %w", err)
		}
	} else {
		qR, err = b.FastRoPE(qT, a.ropeDims, false, a.ropeTheta, 1.0, startPos, nil, s)
		if err != nil {
			return nil, fmt.Errorf("q rope: %w", err)
		}
		kR, err = b.FastRoPE(kT, a.ropeDims, false, a.ropeTheta, 1.0, startPos, nil, s)
		if err != nil {
			qR.Free()
			return nil, fmt.Errorf("k rope: %w", err)
		}
	}
	defer qR.Free()
	defer kR.Free()

	var kForAttn, vForAttn tensor.Array
	switch {
	case cache != nil && cache.IsInitialized(slot):
		// AppendWindow consumes the retained copies and returns owned views.
		kForAttn, vForAttn, err = cache.AppendWindow(slot, b.RetainArray(kR), b.RetainArray(vT))
		if err != nil {
			return nil, fmt.Errorf("cache append: %w", err)
		}
		defer kForAttn.Free()
		defer vForAttn.Free()
	case cache != nil:
		kForAttn, vForAttn = kR, vT
		if err := cache.Store(slot, b.RetainArray(kR), b.RetainArray(vT)); err != nil {
			return nil, fmt.Errorf("cache store: %w", err)
		}
	default:
		kForAttn, vForAttn = kR, vT
	}

	maskMode := ""
	if S > 1 {
		maskMode = "causal"
	}
	scale := float32(1.0 / math.Sqrt(float64(a.headDim)))
	ctx, err := b.FastScaledDotProductAttention(qR, kForAttn, vForAttn, scale, maskMode, nil, nil, s)
	if err != nil {
		return nil, fmt.Errorf("attention: %w", err)
	}
	defer ctx.Free()

	ctxT, err := b.TransposeAxes(ctx, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, err
	}
	defer ctxT.Free()
	ctxFlat, err := b.Reshape(ctxT, []int{B, S, outDim}, s)
	if err != nil {
		return nil, err
	}
	defer ctxFlat.Free()

	gateSig, err := b.Sigmoid(qGate, s)
	if err != nil {
		return nil, err
	}
	defer gateSig.Free()
	gated, err := b.Multiply(ctxFlat, gateSig, s)
	if err != nil {
		return nil, err
	}
	defer gated.Free()
	return a.oProj.Forward(gated, b, s)
}
