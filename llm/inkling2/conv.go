//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/tensor"
)

// shortConv applies a layer's post-attention or post-MLP depthwise conv and
// adds the residual, scaled by 1/sqrt(kernel+1).
func (m *Model) shortConv(x, weight tensor.Array, seqLen int) (tensor.Array, error) {
	out, err := m.causalConv1D(x, weight, seqLen)
	if err != nil {
		return nil, err
	}
	defer out.Free()

	residual, err := m.b.Add(out, x, m.s)
	if err != nil {
		return nil, fmt.Errorf("conv residual: %w", err)
	}
	defer residual.Free()

	kernel := weight.Shape()[1]
	scaled, err := m.b.Divide(residual, m.o.scalar(float32(math.Sqrt(float64(kernel+1)))), m.s)
	if err != nil {
		return nil, fmt.Errorf("conv scale: %w", err)
	}
	return scaled, nil
}

// causalConv1D runs a depthwise causal conv. x is [B, L, C], weight is
// [C, kernel, 1]. The input is left-padded by kernel-1 so each output
// position sees only itself and earlier tokens.
func (m *Model) causalConv1D(x, weight tensor.Array, seqLen int) (tensor.Array, error) {
	shape := x.Shape()
	channels := shape[len(shape)-1]
	kernel := weight.Shape()[1]

	zeros, err := m.b.Zeros([]int{shape[0], kernel - 1, channels}, tensor.Float32, m.s)
	if err != nil {
		return nil, fmt.Errorf("conv pad zeros: %w", err)
	}
	defer zeros.Free()

	padded, err := m.b.ConcatenateAxis([]tensor.Array{zeros, x}, 1, m.s)
	if err != nil {
		return nil, fmt.Errorf("conv pad: %w", err)
	}
	defer padded.Free()

	// Depthwise: groups=channels, weight [C, kernel, 1], no extra padding.
	out, err := m.b.Conv1D(padded, weight, 1, 0, 1, channels, m.s)
	if err != nil {
		return nil, fmt.Errorf("conv1d: %w", err)
	}
	defer out.Free()

	oshape := out.Shape()
	if oshape[1] == seqLen {
		return m.b.RetainArray(out), nil
	}
	// Keep the last seqLen positions.
	start := make([]int, len(oshape))
	start[1] = oshape[1] - seqLen
	stop := append([]int{}, oshape...)
	strides := make([]int, len(oshape))
	for i := range strides {
		strides[i] = 1
	}
	return m.b.Slice(out, start, stop, strides, m.s)
}
