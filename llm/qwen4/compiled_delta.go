//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// compiledDelta runs gatedDeltaNet.forward for one token with the recurrent
// state and conv rows as explicit inputs and outputs. x is [1, 1, hidden].
func (m *Model) compiledDelta(x tensor.Array, g *gatedDeltaNet, stateIn, convIn *mlx.Array) (tensor.Array, []*mlx.Array, error) {
	b, s := m.b, m.s
	three := []int{1, 1, 1}

	all, err := g.inProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, fmt.Errorf("in_proj: %w", err)
	}
	defer all.Free()
	zFrom := g.convDim
	bFrom := zFrom + g.valueDim
	aFrom := bFrom + g.numV
	// Constant-bounded slices, not SplitAxis: the trace runs on
	// shape-undefined inputs and cannot infer a split's output shapes.
	mixed, err := b.Slice(all, []int{0, 0, 0}, []int{1, 1, zFrom}, three, s)
	if err != nil {
		return nil, nil, err
	}
	defer mixed.Free()
	z, err := b.Slice(all, []int{0, 0, zFrom}, []int{1, 1, bFrom}, three, s)
	if err != nil {
		return nil, nil, err
	}
	defer z.Free()
	bOut, err := b.Slice(all, []int{0, 0, bFrom}, []int{1, 1, aFrom}, three, s)
	if err != nil {
		return nil, nil, err
	}
	defer bOut.Free()
	a, err := b.Slice(all, []int{0, 0, aFrom}, []int{1, 1, aFrom + g.numV}, three, s)
	if err != nil {
		return nil, nil, err
	}
	defer a.Free()

	convInput, err := b.ConcatenateAxis([]tensor.Array{tensor.Array(convIn), mixed}, 1, s)
	if err != nil {
		return nil, nil, err
	}
	defer convInput.Free()
	convOut, err := b.Conv1D(convInput, g.conv1d, 1, 0, 1, g.convDim, s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv1d: %w", err)
	}
	defer convOut.Free()
	convAct, err := llm.SiLU(convOut, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer convAct.Free()

	qPart, err := b.Slice(convAct, []int{0, 0, 0}, []int{1, 1, g.keyDim}, three, s)
	if err != nil {
		return nil, nil, err
	}
	defer qPart.Free()
	kPart, err := b.Slice(convAct, []int{0, 0, g.keyDim}, []int{1, 1, 2 * g.keyDim}, three, s)
	if err != nil {
		return nil, nil, err
	}
	defer kPart.Free()
	vPart, err := b.Slice(convAct, []int{0, 0, 2 * g.keyDim}, []int{1, 1, g.convDim}, three, s)
	if err != nil {
		return nil, nil, err
	}
	defer vPart.Free()

	q, err := reshapeHeads(b, s, qPart, 1, 1, g.numK, g.dk)
	if err != nil {
		return nil, nil, err
	}
	defer q.Free()
	k, err := reshapeHeads(b, s, kPart, 1, 1, g.numK, g.dk)
	if err != nil {
		return nil, nil, err
	}
	defer k.Free()
	v, err := reshapeHeads(b, s, vPart, 1, 1, g.numV, g.dv)
	if err != nil {
		return nil, nil, err
	}
	defer v.Free()

	invScale := 1.0 / math.Sqrt(float64(g.dk))
	rmsEps := float32(1e-6 * invScale * invScale)
	qNorm, err := scaleRMSNorm(q, float32(invScale*invScale), rmsEps, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer qNorm.Free()
	kNorm, err := scaleRMSNorm(k, float32(invScale), rmsEps, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer kNorm.Free()

	beta, err := b.Sigmoid(bOut, s)
	if err != nil {
		return nil, nil, err
	}
	defer beta.Free()
	decay, err := decayGate(g.ALog, a, g.DTBias, b, s)
	if err != nil {
		return nil, nil, err
	}
	defer decay.Free()

	y, newState, err := gatedDeltaUpdate(qNorm, kNorm, v, decay, beta, tensor.Array(stateIn), b, s)
	if err != nil {
		return nil, nil, err
	}
	defer y.Free()

	// Trailing conv rows for the next step: the last convK-1 rows of the
	// concatenated input, which is exactly this token preceded by the
	// cached rows.
	convTail, err := b.Slice(convInput, []int{0, 1, 0}, []int{1, g.convK, g.convDim}, three, s)
	if err != nil {
		newState.Free()
		return nil, nil, err
	}

	zHeads, err := reshapeHeads(b, s, z, 1, 1, g.numV, g.dv)
	if err != nil {
		convTail.Free()
		newState.Free()
		return nil, nil, err
	}
	defer zHeads.Free()
	out, err := rmsNormGated(y, zHeads, g.norm, b, s)
	if err != nil {
		convTail.Free()
		newState.Free()
		return nil, nil, err
	}
	defer out.Free()
	outFlat, err := b.Reshape(out, []int{1, 1, g.valueDim}, s)
	if err != nil {
		convTail.Free()
		newState.Free()
		return nil, nil, err
	}
	defer outFlat.Free()
	projOut, err := g.outProj.Forward(outFlat, b, s)
	if err != nil {
		convTail.Free()
		newState.Free()
		return nil, nil, err
	}
	return projOut, []*mlx.Array{newState.(*mlx.Array), convTail.(*mlx.Array)}, nil
}
