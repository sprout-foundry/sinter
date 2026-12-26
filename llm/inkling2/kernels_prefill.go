//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// convPrefillSource is convStepSource for a prefill chunk: the row count is
// an input rather than a template argument, so chunks of any length share
// one compiled kernel. out = (conv(x) + x) / sqrt(K+1) [+ resIn], with the
// conv's first K-1 taps reading state; nextState is x's last K-1 rows.
const convPrefillSource = `
    const uint rows = uint(sizes[0]);
    const uint i = thread_position_in_grid.x;
    if (i >= rows * C) {
        return;
    }
    const uint c = i % C;
    const uint r = i / C;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < K; j++) {
        const int v = int(r) + j - (K - 1);
        const float tap = v >= 0 ? float(x[size_t(v) * C + c]) : state[(r + j) * C + c];
        acc += float(weight[c * K + j]) * tap;
    }
    float o = (acc + float(x[i])) * denom[0];
    if (RES) {
        o += float(resIn[i]);
    }
    out[i] = OutT(o);
    if (r + K - 1 >= rows) {
        // One of the last K-1 rows: it is a row of the next call's state.
        const int slot = int(r) - int(rows) + (K - 1);
        nextState[slot * C + c] = float(x[i]);
    }
    if (rows < K - 1 && r == 0) {
        // Too few rows to fill the state: the oldest slots carry over.
        for (int j = 0; j < K - 1 - int(rows); j++) {
            nextState[j * C + c] = state[(rows + j) * C + c];
        }
    }
`

var convPrefillKernel *mlx.MetalKernel

// convPrefill is shortConv over a prefill chunk x [1, L, C] as one kernel,
// with res [1, L, C] added after the scale when given. The output is in dt;
// the state is [1, K-1, C] fp32 like the op form's.
func (m *Model) convPrefill(x, weight, state, res tensor.Array, dt tensor.Dtype) (tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	if len(shape) != 3 || shape[0] != 1 {
		return nil, nil, fmt.Errorf("inkling2: conv prefill needs [1, L, C], got %v", shape)
	}
	rows, c := shape[1], shape[2]
	kernel := weight.Shape()[1]
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil, err
	}
	k, err := m.rowKernel(&convPrefillKernel, "inkling2_conv_prefill",
		[]string{"x", "state", "weight", "resIn", "denom", "sizes"}, []string{"out", "nextState"}, convPrefillSource)
	if err != nil {
		return nil, nil, err
	}
	var owned []tensor.Array
	defer func() {
		for _, a := range owned {
			freeArr(a)
		}
	}()
	if state == nil {
		if state, err = m.b.Zeros([]int{1, kernel - 1, c}, tensor.Float32, m.s); err != nil {
			return nil, nil, err
		}
		owned = append(owned, state)
	}
	if st := state.Shape(); len(st) != 3 || st[1] != kernel-1 || st[2] != c || state.Dtype() != tensor.Float32 {
		return nil, nil, fmt.Errorf("inkling2: conv prefill state %v %v does not fit kernel %d x %d", st, state.Dtype(), kernel, c)
	}
	hasRes := res != nil
	if !hasRes {
		if res, err = m.zeroVec(c); err != nil {
			return nil, nil, err
		}
	} else if rs := res.Shape(); len(rs) != 3 || rs[1] != rows || rs[2] != c {
		return nil, nil, fmt.Errorf("inkling2: conv prefill residual %v does not fit %v", rs, shape)
	}
	sizes, err := m.b.NewArrayFromInt32([]int32{int32(rows)}, []int{1})
	if err != nil {
		return nil, nil, err
	}
	owned = append(owned, sizes)

	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg([]int{1, rows, c}, mlx.Dtype(dt)); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddOutputArg([]int{1, kernel - 1, c}, mlx.Float32); err != nil {
		return nil, nil, err
	}
	if err := cfg.SetGrid(rows*c, 1, 1); err != nil {
		return nil, nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, nil, err
	}
	for _, ta := range []struct {
		n string
		v int
	}{{"C", c}, {"K", kernel}} {
		if err := cfg.AddTemplateArgInt(ta.n, ta.v); err != nil {
			return nil, nil, err
		}
	}
	if err := cfg.AddTemplateArgBool("RES", hasRes); err != nil {
		return nil, nil, err
	}
	for _, ta := range []struct {
		n  string
		dt tensor.Dtype
	}{{"T", x.Dtype()}, {"W", weight.Dtype()}, {"OutT", dt}} {
		if err := cfg.AddTemplateArgDtype(ta.n, mlx.Dtype(ta.dt)); err != nil {
			return nil, nil, err
		}
	}
	denom := float32(1.0 / math.Sqrt(float64(kernel+1)))
	outs, err := k.Apply([]*mlx.Array{x.(*mlx.Array), state.(*mlx.Array), weight.(*mlx.Array), res.(*mlx.Array),
		m.o.scalar(denom).(*mlx.Array), sizes.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, nil, fmt.Errorf("inkling2: conv prefill: %w", err)
	}
	return outs[0], outs[1], nil
}
