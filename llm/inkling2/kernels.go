//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"math"
	"sync"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// Fused Metal kernels for the operations that mlx-lm's reference
// implementation runs as single launches, but that the multi-op path
// expands into a dozen kernels each. Decode cost here scales with the
// number of graph nodes per token (a node costs microseconds of CPU to
// schedule whether or not the GPU is busy), so replacing a chain of
// elementwise ops with one kernel is worth more than any of the ops'
// arithmetic.

// depthAttentionSource is the reference's depth attention: a softmax over
// the block axis where each learned query scores every snapshot. One
// threadgroup reduces one (position, query) row over the hidden axis.
//
// Layouts: blocks [K, rows, D] (contiguous), partial [rows, D] dtype PT,
// queries [Q, D]; out [rows, Q, D]. With NORM, partial is RMS-normalized
// with eps first.
const depthAttentionSource = `
    constexpr int N = K + 1;
    uint row = threadgroup_position_in_grid.x;
    uint rows = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    float inv = 1.0f;
    if (NORM) {
        // The row's unweighted RMS norm, summed in the order of MLX's
        // rms_single_row so the result matches the RMSNorm op bit for bit:
        // virtual threads of four contiguous reads, grouped by 32 per
        // simd_sum, then one simd_sum over the group sums.
        constexpr int VS = ((D + 3) / 4 + 31) / 32;
        threadgroup float sums[32];
        threadgroup float invShared[1];
        if (sg == 0) {
            sums[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device PT* pr = partial + size_t(row) * D;
        for (int vs = sg; vs < VS; vs += TG / 32) {
            int base = (vs * 32 + lane) * 4;
            float a = 0.0f;
            for (int i = 0; i < 4; i++) {
                float v = base + i < D ? float(pr[base + i]) : 0.0f;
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
                invShared[0] = metal::precise::rsqrt(a / float(uint(D)) + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv = invShared[0];
    }

    float acc[N * Q];
    for (int i = 0; i < N * Q; i++) {
        acc[i] = 0.0f;
    }
    const device PT* prow = partial + size_t(row) * D;
    if (D % 4 == 0) {
        // Four values per load; the products of one float4 are summed
        // left to right before joining the lane's running sum.
        const device float4* b4 = (const device float4*)blocks;
        const device float4* q4 = (const device float4*)queries;
        for (int d4 = tid; d4 < D / 4; d4 += TG) {
            float4 x[N];
            for (int i = 0; i < K; i++) {
                x[i] = b4[(size_t(i) * rows + row) * (D / 4) + d4];
            }
            float4 pv = float4(float(prow[4 * d4]), float(prow[4 * d4 + 1]), float(prow[4 * d4 + 2]), float(prow[4 * d4 + 3]));
            x[K] = NORM ? pv * inv : pv;
            for (int j = 0; j < Q; j++) {
                float4 qv = q4[j * (D / 4) + d4];
                for (int i = 0; i < N; i++) {
                    acc[i * Q + j] += x[i].x * qv.x + x[i].y * qv.y + x[i].z * qv.z + x[i].w * qv.w;
                }
            }
        }
    } else for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = NORM ? float(partial[size_t(row) * D + d]) * inv : float(partial[size_t(row) * D + d]);
        for (int j = 0; j < Q; j++) {
            float qv = queries[j * D + d];
            for (int i = 0; i < N; i++) {
                acc[i * Q + j] += x[i] * qv;
            }
        }
    }

    threadgroup float buf[N * Q][TG / 32];
    for (int i = 0; i < N * Q; i++) {
        float v = simd_sum(acc[i]);
        if (lane == 0) {
            buf[i][sg] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One thread per score sums its simdgroup partials, then one thread per
    // query takes the softmax, rather than every thread doing all of it.
    threadgroup float ws[N * Q];
    if (tid < uint(N * Q)) {
        float t = 0.0f;
        for (int s = 0; s < TG / 32; s++) {
            t += buf[tid][s];
        }
        ws[tid] = t * scale[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(Q)) {
        int j = tid;
        float m = -INFINITY;
        for (int i = 0; i < N; i++) {
            m = max(m, ws[i * Q + j]);
        }
        float z = 0.0f;
        for (int i = 0; i < N; i++) {
            ws[i * Q + j] = metal::exp(ws[i * Q + j] - m);
            z += ws[i * Q + j];
        }
        for (int i = 0; i < N; i++) {
            ws[i * Q + j] /= z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[N * Q];
    for (int i = 0; i < N * Q; i++) {
        w[i] = ws[i];
    }

    if (D % 4 == 0) {
        const device float4* b4 = (const device float4*)blocks;
        device float4* o4 = (device float4*)out;
        for (int d4 = tid; d4 < D / 4; d4 += TG) {
            float4 x[N];
            for (int i = 0; i < K; i++) {
                x[i] = b4[(size_t(i) * rows + row) * (D / 4) + d4];
            }
            float4 pv = float4(float(prow[4 * d4]), float(prow[4 * d4 + 1]), float(prow[4 * d4 + 2]), float(prow[4 * d4 + 3]));
            x[K] = NORM ? pv * inv : pv;
            for (int j = 0; j < Q; j++) {
                float4 o = 0.0f;
                for (int i = 0; i < N; i++) {
                    o += w[i * Q + j] * x[i];
                }
                o4[(size_t(row) * Q + j) * (D / 4) + d4] = o;
            }
        }
    } else for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = NORM ? float(partial[size_t(row) * D + d]) * inv : float(partial[size_t(row) * D + d]);
        for (int j = 0; j < Q; j++) {
            float o = 0.0f;
            for (int i = 0; i < N; i++) {
                o += w[i * Q + j] * x[i];
            }
            out[(size_t(row) * Q + j) * D + d] = o;
        }
    }
`

// routingSource is the reference's expert routing: sigmoid scores, the
// selection bias, top-k with ties going to the lower expert id, and the
// normalized, scaled weights, all in one launch. One threadgroup handles one
// token with a thread per expert: each counts the experts that beat its
// biased score, and the k with a count below k store themselves at that
// rank.
//
// logits [rows, E], bias [E]; inds [rows, K] uint32, weights [rows, K].
const routingSource = `
    uint token = threadgroup_position_in_grid.x;
    int e = thread_position_in_threadgroup.x;
    threadgroup float ranked[E];
    threadgroup float picked[K];
    auto row = logits + size_t(token) * E;
    float x = row[e] * multiplier[0];
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    float score = x < 0 ? y : 1.0f - y;
    float biased = score + bias[e];
    ranked[e] = biased;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int rank = 0;
    for (int j = 0; j < E; j++) {
        float o = ranked[j];
        rank += (o > biased || (o == biased && j < e)) ? 1 : 0;
    }
    if (rank < K) {
        inds[size_t(token) * K + rank] = e;
        picked[rank] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        float total = 0.0f;
        for (int k = 0; k < K; k++) {
            total = picked[k] + total;
        }
        for (int k = 0; k < K; k++) {
            weights[size_t(token) * K + k] = picked[k] / (total + eps[0]) * scale[0];
        }
    }
`

var (
	kernelsMu     sync.Mutex
	depthKernel   *mlx.MetalKernel
	routingKernel *mlx.MetalKernel
	routerEps     tensor.Array
)

// kernelBackend reports whether the fused kernels can run. The kernels
// type-assert their inputs to *mlx.Array, which would panic on another
// backend; callers fall back to the multi-op path on error.
func (m *Model) kernelBackend() (tensor.Backend, *mlx.Stream, error) {
	if !m.b.Available() || m.b.Name() != "metal" {
		return nil, nil, fmt.Errorf("inkling2: fused kernels need the MLX backend, got %s", m.b.Name())
	}
	s, ok := m.s.(*mlx.Stream)
	if !ok {
		return nil, nil, fmt.Errorf("inkling2: fused kernels need an MLX stream")
	}
	return m.b, s, nil
}

// rowThreads is the reference's threadgroup width for a kernel whose
// threadgroup reduces one row of dim values: a multiple of 32 near dim/8.
func rowThreads(dim int) int {
	t := dim / 8 / 32 * 32
	if t < 32 {
		t = 32
	}
	if t > 1024 {
		t = 1024
	}
	return t
}

// depthThreads is the depth attention's threadgroup size for n scored
// rows (blocks plus the partial) and q queries: one float4 of the row per
// thread while the per-thread scores are few, else 288. With more scores
// the wide groups no longer launch for want of registers.
func depthThreads(dim, n, q int) int {
	if dim%4 != 0 {
		return rowThreads(dim)
	}
	t := (dim/4 + 31) / 32 * 32
	if n > 6 || q > 4 {
		return min(t, 288)
	}
	return min(t, 640)
}

// fusedBlockAttention is blockAttention as one kernel: blocks is [K, B, L, H]
// float32, h is [B, L, H] float32, query is [H] or [Q, H] float32. The result
// has the shape blockAttention returns.
func (m *Model) fusedBlockAttention(query, blocks, h tensor.Array) (tensor.Array, error) {
	return m.depthAttention(query, blocks, h, nil)
}

// fusedBlockAttentionNorm is fusedBlockAttention of h's unweighted RMS norm
// with eps, bit-identical to normalizing h with unweightedRMSNorm first. h may
// be float32 or bfloat16.
func (m *Model) fusedBlockAttentionNorm(query, blocks, h tensor.Array, eps float32) (tensor.Array, error) {
	return m.depthAttention(query, blocks, h, &eps)
}

func (m *Model) depthAttention(query, blocks, h tensor.Array, eps *float32) (tensor.Array, error) {
	hdt := h.Dtype()
	if query.Dtype() != tensor.Float32 || (hdt != tensor.Float32 && (eps == nil || hdt != tensor.BFloat16)) {
		return nil, fmt.Errorf("inkling2: depth attention needs float32 inputs")
	}
	// Past 4096 MLX's RMSNorm loops over the row in another order.
	if eps != nil && h.Shape()[len(h.Shape())-1] > 4096 {
		return nil, fmt.Errorf("inkling2: normalizing depth attention needs hidden <= 4096")
	}
	// MLX elides a kernel fed a zero-size input, so an empty block stack
	// must take the op-by-op path.
	if blocks.Size() == 0 {
		return nil, fmt.Errorf("inkling2: depth attention has no blocks")
	}
	b, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	_ = b

	kernelsMu.Lock()
	if depthKernel == nil {
		k, kerr := mlx.NewMetalKernel("depth_attention",
			[]string{"blocks", "partial", "queries", "scale", "eps"},
			[]string{"out"}, depthAttentionSource, true, false)
		if kerr != nil {
			kernelsMu.Unlock()
			return nil, kerr
		}
		depthKernel = k
	}
	k := depthKernel
	kernelsMu.Unlock()

	shape := h.Shape()
	seqLen := shape[1]
	hidden := shape[len(shape)-1]
	qShape := query.Shape()
	nQueries := 1
	if len(qShape) == 2 {
		nQueries = qShape[0]
	}
	numBlocks := 0
	if len(blocks.Shape()) > 0 {
		numBlocks = blocks.Shape()[0]
	}
	rows := shape[0] * seqLen
	tg := depthThreads(hidden, numBlocks+1, nQueries)

	// queries is [H] or [Q, H]; the kernel indexes it as [Q, D] rows, which
	// is the same memory either way, so it needs no reshape.
	scale := float32(1.0 / math.Sqrt(float64(hidden)))
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	// One query: the kernel writes out[(b*L + l)*D + d], which is [B, L, H]
	// directly. More queries add the axis before the hidden one.
	outShape := []int{shape[0], seqLen, nQueries, hidden}
	if nQueries == 1 {
		outShape = []int{shape[0], seqLen, hidden}
	}
	if err := cfg.AddOutputArg(outShape, mlx.Float32); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(rows*tg, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(tg, 1, 1); err != nil {
		return nil, err
	}
	for _, a := range []struct {
		name string
		v    int
	}{{"K", numBlocks}, {"D", hidden}, {"Q", nQueries}, {"TG", tg}} {
		if err := cfg.AddTemplateArgInt(a.name, a.v); err != nil {
			return nil, err
		}
	}
	var epsV float32
	if eps != nil {
		epsV = *eps
	}
	if err := cfg.AddTemplateArgBool("NORM", eps != nil); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("PT", mlx.Dtype(hdt)); err != nil {
		return nil, err
	}
	outs, err := k.Apply([]*mlx.Array{
		blocks.(*mlx.Array), h.(*mlx.Array), query.(*mlx.Array), m.o.scalar(scale).(*mlx.Array), m.o.scalar(epsV).(*mlx.Array),
	}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: depth attention: %w", err)
	}
	if nQueries == 1 {
		return outs[0], nil
	}
	// [B, L, Q, H] -> [B, L, Q*H].
	flat, ferr := m.b.Reshape(outs[0], []int{shape[0], seqLen, nQueries * hidden}, m.s)
	outs[0].Free()
	if ferr != nil {
		return nil, ferr
	}
	return flat, nil
}

// fusedExpertRouting is the router's top-k as one kernel: logits is [L, E]
// float32, bias is [E]. Returns the [L, topK] uint32 expert ids and the
// [L, topK] float32 routing weights, already normalized and scaled.
func (m *Model) fusedExpertRouting(logits, bias tensor.Array, topK int, routeScale float32) (tensor.Array, tensor.Array, error) {
	if logits.Dtype() != tensor.Float32 || bias.Dtype() != tensor.Float32 {
		return nil, nil, fmt.Errorf("inkling2: expert routing needs float32 inputs")
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil, err
	}

	kernelsMu.Lock()
	if routingKernel == nil {
		k, kerr := mlx.NewMetalKernel("expert_routing",
			[]string{"logits", "bias", "multiplier", "eps", "scale"},
			[]string{"inds", "weights"}, routingSource, true, false)
		if kerr != nil {
			kernelsMu.Unlock()
			return nil, nil, kerr
		}
		routingKernel = k
	}
	if routerEps == nil {
		routerEps, err = m.b.NewArrayFromFloat32([]float32{routerScoreEps}, []int{1})
		if err != nil {
			kernelsMu.Unlock()
			return nil, nil, err
		}
	}
	k := routingKernel
	kernelsMu.Unlock()

	shape := logits.Shape()
	numExperts := shape[len(shape)-1]
	rows := 1
	for _, d := range shape[:len(shape)-1] {
		rows *= d
	}
	outShape := append(append([]int{}, shape[:len(shape)-1]...), topK)
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outShape, mlx.UInt32); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddOutputArg(outShape, mlx.Float32); err != nil {
		return nil, nil, err
	}
	if numExperts%32 != 0 || numExperts > 1024 || topK > numExperts {
		return nil, nil, fmt.Errorf("inkling2: expert routing kernel needs a multiple of 32 experts up to 1024, got %d", numExperts)
	}
	if err := cfg.SetGrid(rows*numExperts, 1, 1); err != nil {
		return nil, nil, err
	}
	if err := cfg.SetThreadGroup(numExperts, 1, 1); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgInt("E", numExperts); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgInt("K", topK); err != nil {
		return nil, nil, err
	}
	outs, err := k.Apply([]*mlx.Array{
		logits.(*mlx.Array), bias.(*mlx.Array),
		m.o.scalar(1).(*mlx.Array), routerEps.(*mlx.Array), m.o.scalar(routeScale).(*mlx.Array),
	}, cfg, s)
	if err != nil {
		return nil, nil, fmt.Errorf("inkling2: expert routing: %w", err)
	}
	return outs[0], outs[1], nil
}

// routerScoreEps is the reference's routing denominator epsilon.
const routerScoreEps = 1e-20

// onesRow returns a cached all-ones [d] float32 row: the neutral scale for
// the L2-clip kernel.
func (m *Model) onesRow(d int) (tensor.Array, error) {
	if a, ok := m.o.onesRows[d]; ok {
		return a, nil
	}
	z, err := m.b.Zeros([]int{d}, tensor.Float32, m.s)
	if err != nil {
		return nil, err
	}
	ones, err := m.b.Add(z, m.o.scalar(1), m.s)
	z.Free()
	if err != nil {
		return nil, err
	}
	if err := ones.Eval(); err != nil {
		ones.Free()
		return nil, err
	}
	if m.o.onesRows == nil {
		m.o.onesRows = map[int]tensor.Array{}
	}
	m.o.onesRows[d] = ones
	return ones, nil
}

// l2ClipSource is the reference's _l2_clip: x*scale in fp32, each row
// scaled down to threshold when its L2 norm exceeds it, cast back to the
// input dtype. One simdgroup per row of at most 128 values.
//
// x [..., D] dtype T, scale [heads, D] dtype ST (or a [D] ones row), thresh
// [1], tau [1] (a factor applied after the clip: the full layers' log
// scale); out [..., D] in x's dtype.
const l2ClipSource = `
    constexpr int PER = (D + 31) / 32;
    size_t row = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    const device T* xp = x + row * D;
    const device ST* sc = scale + (SCALED && H > 1 ? (row - (row / H) * H) * D : 0);
    float v[PER];
    float ss = 0.0f;
    for (int i = 0; i < PER; i++) {
        int d = lane + 32 * i;
        v[i] = d < D ? float(xp[d]) * sc[d] : 0.0f;
        ss += v[i] * v[i];
    }
    float norm = metal::sqrt(simd_sum(ss));
    // The heads of one query row are consecutive, so row / H is the query
    // row; TAU_PER_ROW selects a per-row tau.
    float r = min(thresh[0] / (norm + 1e-6f), 1.0f) * tau[TAU_PER_ROW ? row / H : 0];
    // HM lays the output out heads-major: [heads, rows, D] from [rows, heads, D].
    size_t orow = row;
    if (HM) {
        orow = (row % H) * ROWS + (row / H);
    }
    device T* op = out + orow * D;
    for (int i = 0; i < PER; i++) {
        int d = lane + 32 * i;
        if (d < D) {
            op[d] = T(v[i] * r);
        }
    }
`

// rmsNormRowSource is an unweighted RMS norm over the last axis of a row,
// computed in fp32 and cast to the output dtype. One simdgroup per row of
// at most 128 values.
//
// x [..., D], eps [1]; out [..., D] of type OutT.
const rmsNormRowSource = `
    constexpr int PER = (D + 31) / 32;
    size_t row = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    const device T* xp = x + row * D;
    float v[PER];
    float ss = 0.0f;
    for (int i = 0; i < PER; i++) {
        int d = lane + 32 * i;
        v[i] = d < D ? float(xp[d]) : 0.0f;
        ss += v[i] * v[i];
    }
    float inv = metal::rsqrt(simd_sum(ss) / D + eps[0]);
    size_t orow = HM ? (row - (row / H) * H) * ROWS + row / H : row;
    device OutT* op = out + orow * D;
    for (int i = 0; i < PER; i++) {
        int d = lane + 32 * i;
        if (d < D) {
            op[d] = OutT(v[i] * inv);
        }
    }
`

// swigluSource is the reference's _softcapped_swiglu on interleaved gate/up
// columns: the checkpoint stores gate at even columns and up at odd, so one
// thread reads one (gate, up) pair and writes one activation.
//
// gu [..., 2*inter] (gather_qmm output), gateCap [1], upCap [1];
// act [..., inter].
const swigluSource = `
    size_t i = thread_position_in_grid.x;
    size_t inter = gu_shape[gu_ndim - 1] / 2;
    size_t row = i / inter;
    auto g = gu + row * (2 * inter) + 2 * (i - row * inter);
    float gate = g[0];
    float up = g[1];
    float gc = metal::tanh(gate / gateCap[0]) * gateCap[0];
    float uc = metal::tanh(up / upCap[0]) * upCap[0];
    act[i] = gc / (1.0f + metal::exp(-gate)) * uc;
`

var (
	l2ClipKernel   *mlx.MetalKernel
	rmsRowKernel   *mlx.MetalKernel
	swigluKernel   *mlx.MetalKernel
	swigluActDtype = tensor.Float32
)

// simdRowKernel returns a lazily built kernel whose grid is rows*32 threads
// and whose threadgroup is 256.
func (m *Model) rowKernel(slot **mlx.MetalKernel, name string, inputs, outputs []string, src string) (*mlx.MetalKernel, error) {
	kernelsMu.Lock()
	defer kernelsMu.Unlock()
	if *slot == nil {
		k, err := mlx.NewMetalKernel(name, inputs, outputs, src, true, false)
		if err != nil {
			return nil, err
		}
		*slot = k
	}
	return *slot, nil
}

// fusedL2Clip is l2Clip as one kernel: scales each row by the matching
// head's scale (a [heads, D] tensor; nil leaves the rows unscaled), then
// clips to threshold. The result is in x's dtype, like the reference's
// cast-back. x is [..., heads, D] row-major.
func (m *Model) fusedL2Clip(x, scale tensor.Array, threshold, tau float32, outShape []int) (tensor.Array, error) {
	return m.fusedL2ClipTau(x, scale, m.o.scalar(tau), threshold, outShape)
}

// fusedL2ClipTau is fusedL2Clip with tau as a [1] array, so the compiled
// step can pass its in-graph log-scale factor. outShape, when given,
// declares the kernel's output shape (same size as x's).
func (m *Model) fusedL2ClipTau(x, scale, tau tensor.Array, threshold float32, outShape []int) (tensor.Array, error) {
	if x.Dtype() != tensor.Float32 && x.Dtype() != tensor.BFloat16 && x.Dtype() != tensor.Float16 {
		return nil, fmt.Errorf("inkling2: l2 clip needs a float input")
	}
	shape := x.Shape()
	d := shape[len(shape)-1]
	if outShape != nil {
		// Flat input: the row length comes from the declared output.
		d = outShape[len(outShape)-1]
	}
	if d > 128 {
		return nil, fmt.Errorf("inkling2: l2 clip kernel handles rows of at most 128, got %d", d)
	}
	// The kernel addresses rows in memory order, so x's own shape does not
	// matter; the per-head scale is indexed by row modulo the head count.
	scaled := scale != nil
	heads := 1
	if scaled {
		if scale.Size()%d != 0 {
			return nil, fmt.Errorf("inkling2: l2 clip scale %v does not match rows of %d", scale.Shape(), d)
		}
		heads = scale.Size() / d
	}
	tauPerRow := tau.Size() > 1
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	k, err := m.rowKernel(&l2ClipKernel, "l2_clip",
		[]string{"x", "scale", "thresh", "tau"}, []string{"out"}, l2ClipSource)
	if err != nil {
		return nil, err
	}
	if !scaled {
		if scale, err = m.onesRow(d); err != nil {
			return nil, err
		}
	}
	rows := x.Size() / d
	// Only a caller's outShape asks for the heads-major transpose; x's own
	// [1, heads, L, D] shape matches the pattern too.
	transpose := isHeadsMajor(outShape)
	if outShape == nil {
		outShape = shape
	} else if shapeProd(outShape) != x.Size() {
		return nil, fmt.Errorf("inkling2: l2 clip out shape %v does not fit %v", outShape, shape)
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outShape, mlx.Dtype(x.Dtype())); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(rows*32, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("D", d); err != nil {
		return nil, err
	}
	qrows := 1
	if tauPerRow {
		qrows = tau.Size()
	}
	// A heads-major outShape [1, heads, rows, D] fixes both counts.
	hm := false
	if transpose && len(shape) == 4 && shape[2] == outShape[1] {
		hm = true
		heads, qrows = outShape[1], outShape[2]
	}
	if err := cfg.AddTemplateArgInt("H", heads); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("ROWS", qrows); err != nil {
		return nil, err
	}
	hmInt := 0
	if hm {
		hmInt = 1
	}
	if err := cfg.AddTemplateArgInt("HM", hmInt); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgBool("TAU_PER_ROW", tauPerRow && qrows > 1); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgBool("SCALED", scaled); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(x.Dtype())); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("ST", mlx.Dtype(scale.Dtype())); err != nil {
		return nil, err
	}
	outs, err := k.Apply([]*mlx.Array{x.(*mlx.Array), scale.(*mlx.Array), m.o.scalar(threshold).(*mlx.Array),
		tau.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: l2 clip: %w", err)
	}
	return outs[0], nil
}

// fusedRMSRows is an unweighted RMS norm over the last axis as one kernel,
// computed in fp32 and returned in dtype dt.
func (m *Model) fusedRMSRows(x tensor.Array, eps float32, dt tensor.Dtype, outShape []int) (tensor.Array, error) {
	shape := x.Shape()
	d := shape[len(shape)-1]
	if outShape != nil {
		d = outShape[len(outShape)-1]
	}
	if d > 128 {
		return nil, fmt.Errorf("inkling2: rms row kernel handles rows of at most 128, got %d", d)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	k, err := m.rowKernel(&rmsRowKernel, "rms_row",
		[]string{"x", "eps"}, []string{"out"}, rmsNormRowSource)
	if err != nil {
		return nil, err
	}
	rows := x.Size() / d
	transpose := isHeadsMajor(outShape)
	if outShape == nil {
		outShape = shape
	} else if shapeProd(outShape) != x.Size() {
		return nil, fmt.Errorf("inkling2: rms row out shape %v does not fit %v", outShape, shape)
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outShape, mlx.Dtype(dt)); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(rows*32, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("D", d); err != nil {
		return nil, err
	}
	// headsMajor: outShape [1, heads, rows, D] with rows > 1 from an x of
	// [rows, heads, D] rows.
	hm, heads := false, 1
	// x must itself be [.., rows, heads, D] for the transpose to be right.
	if os := outShape; transpose && len(shape) == 4 && shape[2] == os[1] {
		hm, heads = true, os[1]
	}
	if err := cfg.AddTemplateArgInt("H", heads); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("ROWS", rows/heads); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgBool("HM", hm); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(x.Dtype())); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("OutT", mlx.Dtype(dt)); err != nil {
		return nil, err
	}
	outs, err := k.Apply([]*mlx.Array{x.(*mlx.Array), m.o.scalar(eps).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: rms row: %w", err)
	}
	return outs[0], nil
}

// fusedSwiglu is softcappedSwiGLU on the interleaved gather_qmm output as
// one kernel: the even/odd split, both softcaps and the sigmoid-gate in a
// single pass, with no strided intermediate. gu is [..., 2*inter], fp32 or
// fp16; an fp16 gu gives an fp16 activation.
func (m *Model) fusedSwiglu(gu tensor.Array, gateCap, upCap float32) (tensor.Array, error) {
	actDtype := swigluActDtype
	switch gu.Dtype() {
	case tensor.Float32:
	case tensor.Float16:
		actDtype = tensor.Float16
	default:
		return nil, fmt.Errorf("inkling2: swiglu kernel needs an fp32 or fp16 gate_up output")
	}
	shape := gu.Shape()
	if shape[len(shape)-1]%2 != 0 {
		return nil, fmt.Errorf("inkling2: swiglu kernel needs an even gate_up width")
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	k, err := m.rowKernel(&swigluKernel, "softcapped_swiglu",
		[]string{"gu", "gateCap", "upCap"}, []string{"act"}, swigluSource)
	if err != nil {
		return nil, err
	}
	inter := shape[len(shape)-1] / 2
	outShape := append(append([]int{}, shape[:len(shape)-1]...), inter)
	n := gu.Size() / 2
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outShape, actDtype); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(n, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, err
	}
	outs, err := k.Apply([]*mlx.Array{gu.(*mlx.Array), m.o.scalar(gateCap).(*mlx.Array), m.o.scalar(upCap).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: swiglu: %w", err)
	}
	return outs[0], nil
}

// shapeProd is the product of a shape's dimensions.
func shapeProd(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// matvecSource is one fp32 matrix-vector product per simdgroup: a row of w
// times one token's input. Lanes split the row's dot product and reduce
// with simd_sum, matching the matmul's fp32 accumulation.
//
// w [E, H] float32, x [L, H] float32; out [L, E] float32.
const matvecSource = `
    size_t ge = thread_position_in_grid.x / 32;
    if (ge >= L * E) {
        return;
    }
    uint lane = thread_index_in_simdgroup;
    size_t e = ge % E;
    size_t row = ge / E;
    const device float* xp = x + row * H;
    const device float* wp = w + e * H;
    float acc = 0.0f;
    if (H % 4 == 0) {
        // Four values per load: each lane sums its float4s in order.
        const device float4* x4 = (const device float4*)xp;
        const device float4* w4 = (const device float4*)wp;
        for (int i = lane; i < H / 4; i += 32) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else {
        for (int d = lane; d < H; d += 32) {
            acc += xp[d] * wp[d];
        }
    }
    out[ge] = simd_sum(acc);
`

var matvecKernel *mlx.MetalKernel

// fusedMatVec computes x @ w^T for a single-row fp32 input as one kernel:
// w is [out, in] row-major (Linear's matvec layout) and x is [1, 1, in].
// The result has outShape, whose size must be out. It falls back to nil on
// any mismatch so callers can use the Linear path.
func (m *Model) fusedMatVec(w, x tensor.Array, outShape []int) tensor.Array {
	if w == nil || x == nil || w.Dtype() != tensor.Float32 || x.Dtype() != tensor.Float32 {
		return nil
	}
	ws := w.Shape()
	if len(ws) != 2 {
		return nil
	}
	rows, cols := 1, ws[0]
	for _, d := range outShape[:len(outShape)-1] {
		rows *= d
	}
	if outShape[len(outShape)-1] != cols || rows*cols != shapeProd(outShape) {
		return nil
	}
	xs := x.Shape()
	if xs[len(xs)-1] != ws[1] || x.Size()/ws[1] != rows {
		return nil
	}
	_, st, err := m.kernelBackend()
	if err != nil {
		return nil
	}
	kernelsMu.Lock()
	defer kernelsMu.Unlock()
	if matvecKernel == nil {
		k, kerr := mlx.NewMetalKernel("fp32_matvec",
			[]string{"w", "x"}, []string{"out"}, matvecSource, true, false)
		if kerr != nil {
			return nil
		}
		matvecKernel = k
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outShape, mlx.Float32); err != nil {
		return nil
	}
	threads := rows * cols * 32
	tg := 256
	if rows*cols%8 != 0 {
		// The grid must be a multiple of the threadgroup size.
		tg = 32
	}
	if threads < tg {
		tg = threads
	}
	if err := cfg.SetGrid(threads, 1, 1); err != nil {
		return nil
	}
	if err := cfg.SetThreadGroup(tg, 1, 1); err != nil {
		return nil
	}
	if err := cfg.AddTemplateArgInt("E", cols); err != nil {
		return nil
	}
	if err := cfg.AddTemplateArgInt("H", ws[1]); err != nil {
		return nil
	}
	if err := cfg.AddTemplateArgInt("L", rows); err != nil {
		return nil
	}
	outs, err := matvecKernel.Apply([]*mlx.Array{w.(*mlx.Array), x.(*mlx.Array)}, cfg, st)
	if err != nil {
		return nil
	}
	return outs[0]
}
