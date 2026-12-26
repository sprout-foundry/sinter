//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// The q, k and v message gates of one token, as messageDownSource and
// messageUpMixSource run three times over: each threadgroup does exactly
// the single-gate work for its gate, so the results match three
// fusedMessageGate calls bit for bit. Gate g reads x<g>, message slot g of
// msgs [3, H] and its own weights, and writes row g of out.

const messageDown3Source = `
    uint g = threadgroup_position_in_grid.x / R;
    uint r = threadgroup_position_in_grid.x % R;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const device float* x = g == 0 ? x0 : (g == 1 ? x1 : x2);
    const device float* msg = msgs + g * H;
    const device W* w = g == 0 ? w0 : (g == 1 ? w1 : w2);
    threadgroup float red[3][TG / 32];
    float sx = 0.0f;
    float sm = 0.0f;
    if (V4) {
        const device float4* x4 = (const device float4*)x;
        const device float4* m4 = (const device float4*)msg;
        for (int d4 = tid; d4 < H / 4; d4 += TG) {
            float4 a = x4[d4];
            float4 b = m4[d4];
            sx += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sm += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
    } else for (int d = tid; d < H; d += TG) {
        float a = x[d];
        float b = msg[d];
        sx += a * a;
        sm += b * b;
    }
    sx = simd_sum(sx);
    sm = simd_sum(sm);
    if (lane == 0) {
        red[0][sg] = sx;
        red[1][sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tx = 0.0f;
    float tm = 0.0f;
    for (int i = 0; i < TG / 32; i++) {
        tx += red[0][i];
        tm += red[1][i];
    }
    float nx = metal::rsqrt(tx / H + eps[0]);
    float nm = metal::rsqrt(tm / H + eps[0]);
    const device W* wr = w + size_t(r) * 2 * H;
    float acc = 0.0f;
    if (V4) {
        // Four bf16 weights per 64-bit load.
        const device float4* x4 = (const device float4*)x;
        const device float4* m4 = (const device float4*)msg;
        const device uint2* wx = (const device uint2*)wr;
        const device uint2* wm = (const device uint2*)(wr + H);
        for (int d4 = tid; d4 < H / 4; d4 += TG) {
            uint2 a = wx[d4];
            uint2 b = wm[d4];
            float4 fa = float4(as_type<float>(a.x << 16), as_type<float>(a.x & 0xffff0000u), as_type<float>(a.y << 16), as_type<float>(a.y & 0xffff0000u));
            float4 fb = float4(as_type<float>(b.x << 16), as_type<float>(b.x & 0xffff0000u), as_type<float>(b.y << 16), as_type<float>(b.y & 0xffff0000u));
            float4 xv = x4[d4] * nx;
            float4 mv = m4[d4] * nm;
            acc += fa.x * xv.x + fb.x * mv.x + fa.y * xv.y + fb.y * mv.y + fa.z * xv.z + fb.z * mv.z + fa.w * xv.w + fb.w * mv.w;
        }
    } else for (int d = tid; d < H; d += TG) {
        acc += float(wr[d]) * (x[d] * nx) + float(wr[H + d]) * (msg[d] * nm);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        red[2][sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < TG / 32; i++) {
            t += red[2][i];
        }
        out[g * R + r] = t;
    }
`

const messageUpMix3Source = `
    uint t = thread_position_in_grid.x;
    if (t >= 3 * H) {
        return;
    }
    uint g = t / H;
    uint c = t % H;
    const device float* x = g == 0 ? x0 : (g == 1 ? x1 : x2);
    const device float* msg = msgs + g * H;
    const device W* w = g == 0 ? w0 : (g == 1 ? w1 : w2);
    const device float* rk = rank + g * R;
    float f = 0.0f;
    float gg = 0.0f;
    for (int i = 0; i < R; i++) {
        float ri = rk[i];
        f += ri * float(w[size_t(i) * 2 * H + c]);
        gg += ri * float(w[size_t(i) * 2 * H + H + c]);
    }
    f = metal::tanh(f);
    gg = metal::tanh(gg);
    out[t] = (1.0f - f) * x[c] + gg * msg[c];
`

var (
	msgDown3Kernel  *mlx.MetalKernel
	msgUpMix3Kernel *mlx.MetalKernel
)

// fusedMessageGates3 is fusedMessageGate for the q, k and v gates at once:
// xs are the three [1, 1, H] float32 inputs, msgs the [1, 1, 3, H] message
// slots in the same order. Returns the gated inputs stacked as [1, 1, 3, H].
func (m *Model) fusedMessageGates3(gates [3]*messageGateWeights, xs [3]tensor.Array, msgs tensor.Array, eps float32) (tensor.Array, error) {
	h := xs[0].Shape()[len(xs[0].Shape())-1]
	if msgs.Size() != 3*h || msgs.Dtype() != tensor.Float32 {
		return nil, fmt.Errorf("inkling2: message gates need [3, %d] fp32 messages", h)
	}
	var rank int
	var downs, ups [3]tensor.Array
	for i, g := range gates {
		x := xs[i]
		if g == nil || x.Size() != h || x.Dtype() != tensor.Float32 {
			return nil, fmt.Errorf("inkling2: message gates need three gated fp32 rows")
		}
		up := g.up.WT()
		if g.downRows == nil || up == nil || g.up.Bias() != nil || g.down.Bias() != nil {
			return nil, fmt.Errorf("inkling2: message gates need full-precision projections")
		}
		r := g.downRows.Shape()[0]
		if i == 0 {
			rank = r
		}
		if r != rank || g.downRows.Shape()[1] != 2*h || up.Shape()[0] != rank || up.Shape()[1] != 2*h ||
			g.downRows.Dtype() != gates[0].downRows.Dtype() || up.Dtype() != gates[0].up.WT().Dtype() {
			return nil, fmt.Errorf("inkling2: message gates: mismatched weights")
		}
		downs[i], ups[i] = g.downRows, up
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	down, err := m.rowKernel(&msgDown3Kernel, "message_down3",
		[]string{"x0", "x1", "x2", "msgs", "w0", "w1", "w2", "eps"}, []string{"out"}, messageDown3Source)
	if err != nil {
		return nil, err
	}
	mix, err := m.rowKernel(&msgUpMix3Kernel, "message_up_mix3",
		[]string{"rank", "w0", "w1", "w2", "x0", "x1", "x2", "msgs"}, []string{"out"}, messageUpMix3Source)
	if err != nil {
		return nil, err
	}
	arr := func(a tensor.Array) *mlx.Array { return a.(*mlx.Array) }

	const tg = 256
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg([]int{3, rank}, mlx.Float32),
		cfg.SetGrid(3*rank*tg, 1, 1),
		cfg.SetThreadGroup(tg, 1, 1),
		cfg.AddTemplateArgInt("H", h),
		cfg.AddTemplateArgInt("R", rank),
		cfg.AddTemplateArgInt("TG", tg),
		cfg.AddTemplateArgDtype("W", mlx.Dtype(downs[0].Dtype())),
		cfg.AddTemplateArgBool("V4", h%4 == 0 && downs[0].Dtype() == tensor.BFloat16),
	} {
		if err != nil {
			return nil, err
		}
	}
	outs, err := down.Apply([]*mlx.Array{arr(xs[0]), arr(xs[1]), arr(xs[2]), arr(msgs),
		arr(downs[0]), arr(downs[1]), arr(downs[2]), arr(m.o.scalar(eps))}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: message down3: %w", err)
	}
	r := outs[0]
	defer r.Free()

	cfg2 := mlx.NewMetalKernelConfig()
	defer cfg2.Free()
	for _, err := range []error{
		cfg2.AddOutputArg([]int{1, 1, 3, h}, mlx.Float32),
		cfg2.SetGrid(3*h, 1, 1),
		cfg2.SetThreadGroup(min(h, 256), 1, 1),
		cfg2.AddTemplateArgInt("H", h),
		cfg2.AddTemplateArgInt("R", rank),
		cfg2.AddTemplateArgDtype("W", mlx.Dtype(ups[0].Dtype())),
	} {
		if err != nil {
			return nil, err
		}
	}
	outs, err = mix.Apply([]*mlx.Array{r, arr(ups[0]), arr(ups[1]), arr(ups[2]),
		arr(xs[0]), arr(xs[1]), arr(xs[2]), arr(msgs)}, cfg2, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: message up mix3: %w", err)
	}
	return outs[0], nil
}
