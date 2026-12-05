//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledAttention runs fullAttention.forward for one token with the K/V
// buffers as explicit inputs and outputs. The token's key and value are
// scattered into the buffers at pos in-graph; attention runs over the whole
// capacity with an additive mask that hides positions past pos.
//
// x is [1, 1, hidden]. Returns the projected output and the updated (k, v).
func (m *Model) compiledAttention(x tensor.Array, a *fullAttention, pos *mlx.Array, kin, vin *mlx.Array, cap int) (tensor.Array, []*mlx.Array, error) {
	b, s := m.b, m.s
	headDim := a.headDim
	outDim := a.heads * headDim

	qFull, err := a.qProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("q proj: %w", err)
	}
	defer qFull.Free()
	qFull4, err := b.Reshape(qFull, []int{1, 1, a.heads, 2 * headDim}, s)
	if err != nil {
		return nil, nil, err
	}
	defer qFull4.Free()
	one := []int{1, 1, 1, 1}
	q2, err := b.Slice(qFull4, []int{0, 0, 0, 0}, []int{1, 1, a.heads, headDim}, one, s)
	if err != nil {
		return nil, nil, err
	}
	defer q2.Free()
	gate4, err := b.Slice(qFull4, []int{0, 0, 0, headDim}, []int{1, 1, a.heads, 2 * headDim}, one, s)
	if err != nil {
		return nil, nil, err
	}
	defer gate4.Free()
	qGate, err := b.Reshape(gate4, []int{1, 1, outDim}, s)
	if err != nil {
		return nil, nil, err
	}
	defer qGate.Free()

	k2, err := a.kProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("k proj: %w", err)
	}
	defer k2.Free()
	v2, err := a.vProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("v proj: %w", err)
	}
	defer v2.Free()

	qH, err := b.Reshape(q2, []int{1, 1, a.heads, headDim}, s)
	if err != nil {
		return nil, nil, err
	}
	defer qH.Free()
	kH, err := b.Reshape(k2, []int{1, 1, a.kvHeads, headDim}, s)
	if err != nil {
		return nil, nil, err
	}
	defer kH.Free()
	vH, err := b.Reshape(v2, []int{1, 1, a.kvHeads, headDim}, s)
	if err != nil {
		return nil, nil, err
	}
	defer vH.Free()

	qN, err := b.FastRMSNorm(qH, a.qNorm, a.eps, s)
	if err != nil {
		return nil, nil, fmt.Errorf("q norm: %w", err)
	}
	defer qN.Free()
	kN, err := b.FastRMSNorm(kH, a.kNorm, a.eps, s)
	if err != nil {
		return nil, nil, fmt.Errorf("k norm: %w", err)
	}
	defer kN.Free()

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
	vT, err := b.TransposeAxes(vH, []int{0, 2, 1, 3}, s)
	if err != nil {
		return nil, nil, err
	}
	defer vT.Free()

	sm := s.(*mlx.Stream)
	qR, err := mlx.FastRoPEDynamic(qT.(*mlx.Array), a.ropeDims, false, a.ropeTheta, 1.0, pos, nil, sm)
	if err != nil {
		return nil, nil, fmt.Errorf("q rope: %w", err)
	}
	defer qR.Free()
	kR, err := mlx.FastRoPEDynamic(kT.(*mlx.Array), a.ropeDims, false, a.ropeTheta, 1.0, pos, nil, sm)
	if err != nil {
		return nil, nil, fmt.Errorf("k rope: %w", err)
	}
	defer kR.Free()

	rg, err := b.Arange(0, float64(cap), 1, tensor.Int32, s)
	if err != nil {
		return nil, nil, err
	}
	defer rg.Free()
	eq, err := mlx.Equal(rg.(*mlx.Array), pos, sm)
	if err != nil {
		return nil, nil, err
	}
	defer eq.Free()
	eq4, err := b.Reshape(eq, []int{1, 1, cap, 1}, s)
	if err != nil {
		return nil, nil, err
	}
	defer eq4.Free()
	kUpd, err := b.Where(eq4, kR, tensor.Array(kin), s)
	if err != nil {
		return nil, nil, fmt.Errorf("k scatter: %w", err)
	}
	vUpd, err := b.Where(eq4, vT, tensor.Array(vin), s)
	if err != nil {
		kUpd.Free()
		return nil, nil, fmt.Errorf("v scatter: %w", err)
	}

	// Additive mask in q's dtype: an fp32 mask would promote the scores and
	// round differently from the eager path.
	le, err := mlx.LessEqual(rg.(*mlx.Array), pos, sm)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer le.Free()
	zero, err := b.NewArrayFromFloat32([]float32{0}, []int{1})
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer zero.Free()
	negInf, err := b.NewArrayFromFloat32([]float32{float32(math.Inf(-1))}, []int{1})
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer negInf.Free()
	maskVals, err := b.Where(le, zero, negInf, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer maskVals.Free()
	maskCast, err := b.AsType(maskVals, qR.Dtype(), s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer maskCast.Free()
	mask4, err := b.Reshape(maskCast, []int{1, 1, 1, cap}, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer mask4.Free()

	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	ctx, err := b.FastScaledDotProductAttention(qR, kUpd, vUpd, scale, "array", mask4, nil, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, fmt.Errorf("attention: %w", err)
	}
	defer ctx.Free()

	ctxT, err := b.TransposeAxes(ctx, []int{0, 2, 1, 3}, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer ctxT.Free()
	ctxFlat, err := b.Reshape(ctxT, []int{1, 1, outDim}, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer ctxFlat.Free()
	gateSig, err := b.Sigmoid(qGate, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer gateSig.Free()
	gated, err := b.Multiply(ctxFlat, gateSig, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	defer gated.Free()
	out, err := a.oProj.Forward(gated, b, s)
	if err != nil {
		kUpd.Free()
		vUpd.Free()
		return nil, nil, err
	}
	return out, []*mlx.Array{kUpd.(*mlx.Array), vUpd.(*mlx.Array)}, nil
}
