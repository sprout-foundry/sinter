//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/tensor"
)

// shortConv applies a layer's post-attention or post-MLP depthwise conv and
// adds the residual, scaled by 1/sqrt(kernel+1).
//
// state is the previous call's trailing input rows ([B, kernel-1, C]) and is
// nil on the first call. The returned array is the new state, owned by the
// caller.
func (m *Model) shortConv(x, weight, state tensor.Array, seqLen int, outShape []int) (tensor.Array, tensor.Array, error) {
	if seqLen == 1 {
		// One token: the window is the state plus x, so one kernel does the
		// conv, the residual, the scale and the state shift.
		if out, next, err := m.convStep(x, weight, state, nil, weight.Shape()[1], outShape); err == nil {
			return out, next, nil
		}
	} else if outShape == nil {
		if out, next, err := m.convPrefill(x, weight, state, nil, tensor.Float32); err == nil {
			return out, next, nil
		}
	}
	return m.shortConvOps(x, weight, state, seqLen)
}

// shortConvAdd is shortConv with res added to the output, which is cast to
// dt: the residual adds after the post-attention and post-MLP convs.
func (m *Model) shortConvAdd(x, weight, state, res tensor.Array, seqLen int, dt tensor.Dtype) (tensor.Array, tensor.Array, error) {
	if seqLen > 1 {
		if out, next, err := m.convPrefill(x, weight, state, res, dt); err == nil {
			return out, next, nil
		}
	}
	conv, next, err := m.shortConv(x, weight, state, seqLen, nil)
	if err != nil {
		return nil, nil, err
	}
	defer conv.Free()
	sum, err := m.b.Add(res, conv, m.s)
	if err != nil {
		next.Free()
		return nil, nil, fmt.Errorf("conv residual add: %w", err)
	}
	if sum.Dtype() == dt {
		return sum, next, nil
	}
	defer sum.Free()
	cast, err := m.b.AsType(sum, dt, m.s)
	if err != nil {
		next.Free()
		return nil, nil, err
	}
	return cast, next, nil
}

// shortConvRows is shortConv for the compiled step's few query rows, whose
// inputs are packed rows: one kernel does every row. Longer sequences and
// strided inputs fall back to the op form.
func (m *Model) shortConvRows(x, weight, state tensor.Array, rows int, outShape []int) (tensor.Array, tensor.Array, error) {
	if rows >= 1 && rows <= 8 {
		if out, next, err := m.convStep(x, weight, state, nil, weight.Shape()[1], outShape); err == nil {
			return out, next, nil
		}
	}
	return m.shortConvOps(x, weight, state, rows)
}

// shortConvOps is shortConv as separate ops, for prefill lengths and as the
// fallback where the kernel cannot run.
func (m *Model) shortConvOps(x, weight, state tensor.Array, seqLen int) (tensor.Array, tensor.Array, error) {
	out, next, err := m.causalConv1D(x, weight, state, seqLen)
	if err != nil {
		return nil, nil, err
	}
	defer out.Free()

	residual, err := m.b.Add(out, x, m.s)
	if err != nil {
		next.Free()
		return nil, nil, fmt.Errorf("conv residual: %w", err)
	}
	defer residual.Free()

	kernel := weight.Shape()[1]
	scaled, err := m.b.Divide(residual, m.o.scalar(float32(math.Sqrt(float64(kernel+1)))), m.s)
	if err != nil {
		next.Free()
		return nil, nil, fmt.Errorf("conv scale: %w", err)
	}
	return scaled, next, nil
}

// causalConv1D runs a depthwise conv over x with the kernel-1 rows before x
// prepended, then truncates to the input length. It returns the conv output
// and the trailing input rows that the next call needs as its prefix.
//
// Passing the previous call's trailing rows rather than zeros is what makes
// single-token decode match a full prefill: the conv sees the same window of
// inputs either way.
func (m *Model) causalConv1D(x, weight, state tensor.Array, seqLen int) (tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	channels := shape[len(shape)-1]
	kernel := weight.Shape()[1]
	keep := kernel - 1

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

	// Depthwise: groups=channels, weight [C, kernel, 1], no extra padding.
	out, err := m.b.Conv1D(padded, weight, 1, 0, 1, channels, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv1d: %w", err)
	}
	defer out.Free()

	oshape := out.Shape()
	var trimmed tensor.Array
	if oshape[1] == seqLen {
		trimmed = m.b.RetainArray(out)
	} else {
		start := make([]int, len(oshape))
		start[1] = oshape[1] - seqLen
		stop := append([]int{}, oshape...)
		strides := make([]int, len(oshape))
		for i := range strides {
			strides[i] = 1
		}
		trimmed, err = m.b.Slice(out, start, stop, strides, m.s)
		if err != nil {
			return nil, nil, fmt.Errorf("conv trim: %w", err)
		}
	}
	defer trimmed.Free()

	// The next call needs the last `keep` rows of this call's input, which
	// are the tail of the padded buffer.
	nextState, err := m.b.Slice(padded,
		[]int{0, padded.Shape()[1] - keep, 0},
		[]int{shape[0], padded.Shape()[1], channels},
		[]int{1, 1, 1}, m.s)
	if err != nil {
		return nil, nil, fmt.Errorf("conv state: %w", err)
	}

	res, err := m.b.Reshape(trimmed, []int{shape[0], seqLen, channels}, m.s)
	if err != nil {
		nextState.Free()
		return nil, nil, err
	}
	return res, nextState, nil
}
