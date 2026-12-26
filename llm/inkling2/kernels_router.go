//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// routerNormSource is the one-token router with the MLP input norm folded
// in: each threadgroup takes x's weighted RMS norm in the order of MLX's
// rms_single_row, so the normalized values match the RMSNorm op bit for
// bit, then each simdgroup dots them with one router row as matvecSource
// does. Threadgroup 0 also stores the normalized row for the experts.
//
// x [H] float32, nw [H] float32, w [E, H] dtype WT (float32, or bfloat16
// with BF), eps [1]; logits [E],
// normed [H] float32.
const routerNormSource = `
    constexpr int VS = ((H + 3) / 4 + 31) / 32;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sums[32];
    threadgroup float invShared[1];
    if (sg == 0) {
        sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int vs = sg; vs < VS; vs += TG / 32) {
        int base = (vs * 32 + lane) * 4;
        float a = 0.0f;
        for (int i = 0; i < 4; i++) {
            float v = base + i < H ? x[base + i] : 0.0f;
            a += v * v;
        }
        a = simd_sum(a);
        if (lane == 0) {
            sums[vs] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float a = simd_sum(sums[lane]);
        if (lane == 0) {
            invShared[0] = metal::precise::rsqrt(a / float(uint(H)) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = invShared[0];

    if (threadgroup_position_in_grid.x == 0) {
        for (int d = tid; d < H; d += TG) {
            normed[d] = nw[d] * (x[d] * inv);
        }
    }
    uint e = threadgroup_position_in_grid.x * (TG / 32) + sg;
    if (e >= E) {
        return;
    }
    const device WT* wp = w + size_t(e) * H;
    float acc = 0.0f;
    if (H % 4 == 0) {
        const device float4* x4 = (const device float4*)x;
        const device float4* n4 = (const device float4*)nw;
        const device float4* w4 = (const device float4*)wp;
        const device uint2* h4 = (const device uint2*)wp;
        for (int i = lane; i < H / 4; i += 32) {
            float4 xv = n4[i] * (x4[i] * inv);
            float4 wv;
            if (BF) {
                // Four bf16 weights per 64-bit load, widened exactly.
                uint2 u = h4[i];
                wv = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                            as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
            } else {
                wv = w4[i];
            }
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else {
        for (int d = lane; d < H; d += 32) {
            acc += (nw[d] * (x[d] * inv)) * float(wp[d]);
        }
    }
    logits[e] = simd_sum(acc);
`

var routerNormKernel *mlx.MetalKernel

// routerNorm normalizes the one-token MLP input x [1, 1, H] with the
// weighted RMS norm (normWeight, eps) and computes the router logits
// against w [E, H], in one kernel. It returns the logits [1, E] and the
// normalized row [1, 1, H], both float32.
func (m *Model) routerNorm(w, x, normWeight tensor.Array, eps float32) (logits, normed tensor.Array, err error) {
	if w == nil || normWeight == nil {
		return nil, nil, fmt.Errorf("inkling2: router norm needs the matvec router and a norm weight")
	}
	ws, xs := w.Shape(), x.Shape()
	h := xs[len(xs)-1]
	if len(ws) != 2 || ws[1] != h || x.Size() != h || h > 4096 || normWeight.Size() != h ||
		(w.Dtype() != tensor.Float32 && w.Dtype() != tensor.BFloat16) || x.Dtype() != tensor.Float32 || normWeight.Dtype() != tensor.Float32 {
		return nil, nil, fmt.Errorf("inkling2: router norm: shapes or dtypes do not fit")
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil, err
	}
	k, err := m.rowKernel(&routerNormKernel, "inkling2_router_norm",
		[]string{"x", "nw", "w", "eps"}, []string{"logits", "normed"}, routerNormSource)
	if err != nil {
		return nil, nil, err
	}
	const tg = 256
	e := ws[0]
	groups := (e + tg/32 - 1) / (tg / 32)
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg([]int{1, e}, mlx.Float32),
		cfg.AddOutputArg([]int{1, 1, h}, mlx.Float32),
		cfg.SetGrid(groups*tg, 1, 1),
		cfg.SetThreadGroup(tg, 1, 1),
		cfg.AddTemplateArgInt("H", h),
		cfg.AddTemplateArgInt("E", e),
		cfg.AddTemplateArgInt("TG", tg),
		cfg.AddTemplateArgDtype("WT", mlx.Dtype(w.Dtype())),
		cfg.AddTemplateArgBool("BF", w.Dtype() == tensor.BFloat16),
	} {
		if err != nil {
			return nil, nil, err
		}
	}
	outs, err := k.Apply([]*mlx.Array{x.(*mlx.Array), normWeight.(*mlx.Array), w.(*mlx.Array), m.o.scalar(eps).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, nil, fmt.Errorf("inkling2: router norm: %w", err)
	}
	return outs[0], outs[1], nil
}
