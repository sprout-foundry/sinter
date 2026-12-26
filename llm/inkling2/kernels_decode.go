//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// Decode-step kernels. Each replaces a chain of ops that the single-token
// paths run once per layer visit (so 48 times per token) with one launch.

// convStepSource is the static short convolution for one token: the depthwise
// conv over the window [state; x], plus the residual and the 1/sqrt(K+1)
// scale, and the window shifted forward as the next state. The backend's
// Conv1D is a cross-correlation over the padded window, so tap j pairs with
// window row j: tap 0 is the oldest state and tap K-1 the token. (The
// dynamic conv below numbers its taps the other way round.)
//
// x [rows, C] dtype T, state [K-1, C] float32, weight [C, K] dtype W (the
// [C, K, 1] tensor flattened), resIn [rows, C] float32, denom [1];
// out [rows, C] dtype OutT, or with HM [C, rows] (channel-major, the
// [heads, rows, D] layout attention reads), nextState [K-1, C] float32.
// Row r's window is the last K-1 rows of (state; x) before and including r.
//
// With RES, out also carries the block residual: the layer adds it right
// after, so folding it here saves the add. OutT lets the post-MLP conv emit
// the layer's output dtype directly.
const convStepSource = `
    size_t i = thread_position_in_grid.x;
    if (i >= ROWS * C) {
        return;
    }
    size_t c = i % C;
    size_t r = i / C;
    float xv = float(x[i]);
    float acc = 0.0f;
    for (int j = 0; j < K; j++) {
        int v = r + j - (K - 1);
        float tap = v >= 0 ? float(x[v * C + c]) : state[(r + j) * C + c];
        acc += float(weight[c * K + j]) * tap;
    }
    float res = RES ? float(resIn[i]) : 0.0f;
    float o = (acc + xv) * denom[0] + res;
    if (HM) {
        out[c * ROWS + r] = OutT(o);
    } else {
        out[i] = OutT(o);
    }
    if (r == 0) {
        for (int j = 0; j < K - 1; j++) {
            int v = ROWS + j - (K - 1);
            nextState[j * C + c] = v >= 0 ? float(x[v * C + c]) : state[(ROWS + j) * C + c];
        }
    }
`

// convStepMixSource is convStepSource for one row whose input is the
// weighted sum of P expert rows, so the MoE's combine runs inside the
// post-MLP conv: x = sum_p mixW[p] * xs[p].
//
// xs [P, C] float32, mixW [P] float32, state [K-1, C] float32, weight
// [C, K] dtype W, resIn [C], denom [1]; out [C] OutT, nextState [K-1, C].
const convStepMixSource = `
    size_t c = thread_position_in_grid.x;
    if (c >= C) {
        return;
    }
    float xv = 0.0f;
    for (int p = 0; p < P; p++) {
        xv += mixW[p] * xs[p * C + c];
    }
    float acc = 0.0f;
    for (int j = 0; j < K; j++) {
        float tap = j == K - 1 ? xv : state[j * C + c];
        acc += float(weight[c * K + j]) * tap;
    }
    float res = RES ? float(resIn[c]) : 0.0f;
    out[c] = OutT((acc + xv) * denom[0] + res);
    for (int j = 0; j < K - 1; j++) {
        nextState[j * C + c] = j == K - 2 ? xv : state[(j + 1) * C + c];
    }
`

// dynConvStepSource is the dynamic short convolution for one token: the taps
// are a static per-channel bank plus per-token, per-head weights, and the
// result carries the residual and the 1/sqrt(2K+1) scale.
//
// x [rows, C] dtype T, state [K-1, C] float32, stat [K, C] dtype W,
// dyn [rows, H, K] float32 (per-row taps), denom [1]; out [rows, C] float32,
// or with HM [C, rows] channel-major, nextState [K-1, C] float32.
// C is a multiple of H. Tap j of row r reads the input j rows back.
const dynConvStepSource = `
    size_t i = thread_position_in_grid.x;
    if (i >= ROWS * C) {
        return;
    }
    size_t c = i % C;
    size_t r = i / C;
    uint h = c / (C / H);
    float xv = float(x[i]);
    float acc = 0.0f;
    for (int j = 0; j < K; j++) {
        int v = r - j;
        float tap = v >= 0 ? float(x[v * C + c]) : state[(K - 1 - j + r) * C + c];
        acc += (float(stat[j * C + c]) + dyn[r * H * K + h * K + j]) * tap;
    }
    float o = (acc + xv) * denom[0];
    if (HM) {
        out[c * ROWS + r] = o;
    } else {
        out[i] = o;
    }
    if (r == 0) {
        for (int j = 0; j < K - 1; j++) {
            int v = ROWS + j - (K - 1);
            nextState[j * C + c] = v >= 0 ? float(x[v * C + c]) : state[(ROWS + j) * C + c];
        }
    }
`

// messageNormSource builds the message gate's down-projection input: the
// unweighted RMS norm of x and of the message, concatenated along the hidden
// axis, in fp32. One threadgroup of TG threads per row.
//
// x, msg [rows, H] dtype T, eps [1]; out [rows, 2H] float32.
const messageNormSource = `
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const device T* xp = x + size_t(row) * H;
    const device T* mp = msg + size_t(row) * H;
    float sx = 0.0f;
    float sm = 0.0f;
    for (int d = tid; d < H; d += TG) {
        float a = float(xp[d]);
        float b = float(mp[d]);
        sx += a * a;
        sm += b * b;
    }
    threadgroup float red[2][TG / 32];
    float ix = simd_sum(sx);
    float im = simd_sum(sm);
    if (lane == 0) {
        red[0][sg] = ix;
        red[1][sg] = im;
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
    device float* op = out + size_t(row) * 2 * H;
    for (int d = tid; d < H; d += TG) {
        op[d] = float(xp[d]) * nx;
        op[H + d] = float(mp[d]) * nm;
    }
`

// messageGateSource is the message gate's output mix from the up-projection:
// forget = tanh(both[:H]), message = tanh(both[H:]), and
// (1 - forget) * x + message * msg.
//
// both, x, msg [N] float32; out [N] float32.
const messageGateSource = `
    size_t i = thread_position_in_grid.x;
    if (i >= N) {
        return;
    }
    size_t row = i / H;
    size_t d = i - row * H;
    size_t base = row * 2 * H;
    float f = metal::tanh(both[base + d]);
    float g = metal::tanh(both[base + H + d]);
    out[i] = (1.0f - f) * x[i] + g * msg[i];
`

// messageDownSource is the one-token message gate up to its rank vector:
// both inputs RMS-normalized over H, concatenated, and projected by down.
// One threadgroup per rank output; each recomputes the two norms, which
// costs far less than a separate launch.
//
// x, msg [H] float32, w [R, 2H] dtype W (row-major), eps [1]; out [R].
const messageDownSource = `
    uint r = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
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
        out[r] = t;
    }
`

// messageUpMixSource is the rest of the one-token gate: the forget and
// message up-projections of the rank vector, then the mix of
// messageGateSource. One thread per hidden channel, so the weight reads of
// each rank row are contiguous across the threadgroup.
//
// rank [R] float32, w [R, 2H] dtype W (forget columns first), x, msg [H]
// float32; out [H] float32.
const messageUpMixSource = `
    uint c = thread_position_in_grid.x;
    if (c >= H) {
        return;
    }
    float f = 0.0f;
    float g = 0.0f;
    for (int i = 0; i < R; i++) {
        float ri = rank[i];
        f += ri * float(w[size_t(i) * 2 * H + c]);
        g += ri * float(w[size_t(i) * 2 * H + H + c]);
    }
    f = metal::tanh(f);
    g = metal::tanh(g);
    out[c] = (1.0f - f) * x[c] + g * msg[c];
`

// relBiasSource is the one-query relative bias in one kernel: each head's
// relative row scaled and L2-clipped as l2ClipSource does, projected onto
// the bank column at each key's distance, zeroed outside the bank, plus the
// band mask. One thread per (head, key); the 16-value row is recomputed by
// each, which costs less than the two launches it replaces.
//
// rel [H, D] float32, scale [H, D] dtype ST, thresh [1], tau [1],
// proj [D, R] dtype PT, idx [N] int32, inRange [N], band [N] float32;
// out [H, N] float32.
const relBiasSource = `
    uint i = thread_position_in_grid.x;
    if (i >= H * N) {
        return;
    }
    uint n = i % N;
    uint h = i / N;
    float v[D];
    float ss = 0.0f;
    for (int d = 0; d < D; d++) {
        v[d] = rel[h * D + d] * float(scale[h * D + d]);
        ss += v[d] * v[d];
    }
    float r = min(thresh[0] / (metal::sqrt(ss) + 1e-6f), 1.0f) * tau[0];
    int col = idx[n];
    float acc = 0.0f;
    for (int d = 0; d < D; d++) {
        acc += (v[d] * r) * float(proj[d * R + col]);
    }
    out[i] = acc * inRange[n] + band[n];
`

// biasGatherSource builds the additive attention mask for one query from
// each head's relative-bias row: the bank column at each key's distance,
// zeroed outside the bank, plus the band mask.
//
// bank [H, R] float32, idx [N] int32, inRange [N] float32, band [N] float32;
// out [H, N] float32.
const biasGatherSource = `
    size_t i = thread_position_in_grid.x;
    if (i >= ROWS * N * H) {
        return;
    }
    size_t n = i % N;
    size_t q = (i / N) % ROWS;
    size_t h = i / (N * ROWS);
    out[i] = bank[(q * H + h) * R + idx[q * N + n]] * inRange[q * N + n] + band[q * N + n];
`

var (
	convStepKernel     *mlx.MetalKernel
	dynConvKernel      *mlx.MetalKernel
	msgNormKernel      *mlx.MetalKernel
	msgGateKernel      *mlx.MetalKernel
	msgDownKernel      *mlx.MetalKernel
	convMixKernel      *mlx.MetalKernel
	relBiasKernel      *mlx.MetalKernel
	msgUpMixKernel     *mlx.MetalKernel
	msgGateDownKernel  *mlx.MetalKernel
	msgGateUpMixKernel *mlx.MetalKernel
	biasGatherKern     *mlx.MetalKernel
)

// convStep runs the static short conv for one token. x is [1, 1, C]; state
// is [1, K-1, C] float32 or nil for a cold start; weight is [C, K, 1]. With
// res, the block residual is folded into the output. Returns out [1, 1, C]
// float32 and the shifted window [1, K-1, C].
func (m *Model) convStep(x, weight, state, res tensor.Array, kernel int, outShape []int) (tensor.Array, tensor.Array, error) {
	return m.convStepOut(x, weight, state, res, kernel, tensor.Float32, outShape)
}

// convStepOut is convStep with the output cast to dtype dt. x is [1, rows, C]
// with rows >= 1; state is [1, K-1, C] or nil; res, when given, is
// [1, rows, C]. With headsMajor the output is [1, heads, rows, D] (heads =
// C/D rows of the channel-major layout) instead of [1, rows, C]; outShape,
// when given, declares the output shape for one row.
func (m *Model) convStepOut(x, weight, state, res tensor.Array, kernel int, dt tensor.Dtype, outShape []int) (tensor.Array, tensor.Array, error) {
	return m.convStepRows(x, weight, state, res, kernel, dt, outShape, 0)
}

// convStepRows is convStepOut for several rows, optionally emitting the
// heads-major layout: headDim > 0 makes the output [1, C/headDim, rows,
// headDim] from the [rows, C] input.
func (m *Model) convStepRows(x, weight, state, res tensor.Array, kernel int, dt tensor.Dtype, outShape []int, headDim int) (tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	if len(shape) != 3 || shape[0] != 1 || shape[1] < 1 {
		return nil, nil, fmt.Errorf("inkling2: conv step needs [1,rows,C], got %v", shape)
	}
	c := shape[2]
	rows := shape[1]
	if headDim > 0 && c%headDim != 0 {
		return nil, nil, fmt.Errorf("inkling2: conv step: %d channels do not split into head dim %d", c, headDim)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil, err
	}
	k, err := m.rowKernel(&convStepKernel, "conv_step",
		[]string{"x", "state", "weight", "resIn", "denom"}, []string{"out", "nextState"}, convStepSource)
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
	stShape := state.Shape()
	if len(stShape) != 3 || stShape[0] != 1 || stShape[1] != kernel-1 || stShape[2] != c {
		return nil, nil, fmt.Errorf("inkling2: conv step state %v does not fit kernel %d x %d", stShape, kernel, c)
	}
	hasRes := res != nil
	if !hasRes {
		// RES=false never reads resIn; the cached vector only fills the slot.
		if res, err = m.zeroVec(c); err != nil {
			return nil, nil, err
		}
	} else if rs := res.Shape(); len(rs) != 3 || rs[1] != rows || rs[2] != c {
		return nil, nil, fmt.Errorf("inkling2: conv step residual %v does not fit %d rows x %d", rs, rows, c)
	}

	denom := float32(1.0 / math.Sqrt(float64(kernel+1)))
	hm := headDim > 0
	outS := []int{1, rows, c}
	if outShape != nil {
		if shapeProd(outShape) != rows*c {
			return nil, nil, fmt.Errorf("inkling2: conv step out shape %v does not fit %d rows x %d channels", outShape, rows, c)
		}
		if rows == 1 {
			outS = outShape
		}
	}
	if hm {
		outS = []int{1, c / headDim, rows, headDim}
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outS, mlx.Dtype(dt)); err != nil {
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
	}{{"C", c}, {"K", kernel}, {"ROWS", rows}} {
		if err := cfg.AddTemplateArgInt(ta.n, ta.v); err != nil {
			return nil, nil, err
		}
	}
	if err := cfg.AddTemplateArgBool("RES", hasRes); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgBool("HM", hm); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(x.Dtype())); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgDtype("W", mlx.Dtype(weight.Dtype())); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgDtype("OutT", mlx.Dtype(dt)); err != nil {
		return nil, nil, err
	}
	outs, err := k.Apply([]*mlx.Array{x.(*mlx.Array), state.(*mlx.Array), weight.(*mlx.Array), res.(*mlx.Array),
		m.o.scalar(denom).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, nil, fmt.Errorf("inkling2: conv step: %w", err)
	}
	return outs[0], outs[1], nil
}

// dynConvStep runs the dynamic short conv. x is [1, rows, C]; stat is
// [K, C]; dyn is [1, rows, H*K] (per-row taps); state is [1, K-1, C]. With
// headDim > 0 the output is [1, H, rows, headDim] (heads-major) instead of
// [1, rows, C]; outShape, when given, declares the one-row output shape.
func (m *Model) dynConvStep(x, stat, dyn, state tensor.Array, kernel, heads int, outShape []int) (tensor.Array, tensor.Array, error) {
	return m.dynConvStepRows(x, stat, dyn, state, kernel, heads, outShape, 0)
}

// dynConvStepRows is dynConvStep with an optional heads-major output.
func (m *Model) dynConvStepRows(x, stat, dyn, state tensor.Array, kernel, heads int, outShape []int, headDim int) (tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	if len(shape) != 3 || shape[0] != 1 || shape[1] < 1 {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step needs [1,rows,C], got %v", shape)
	}
	c := shape[2]
	rows := shape[1]
	if c%heads != 0 || dyn.Size() != rows*heads*kernel {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step: %d channels, %d heads, taps %v", c, heads, dyn.Shape())
	}
	if headDim > 0 && c%headDim != 0 {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step: %d channels do not split into head dim %d", c, headDim)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil, err
	}
	k, err := m.rowKernel(&dynConvKernel, "dyn_conv_step",
		[]string{"x", "state", "stat", "dyn", "denom"}, []string{"out", "nextState"}, dynConvStepSource)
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

	denom := float32(1.0 / math.Sqrt(float64(2*kernel+1)))
	hm := headDim > 0
	outS := []int{1, rows, c}
	if outShape != nil && rows == 1 {
		outS = outShape
	} else if outShape != nil && shapeProd(outShape) != rows*c {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step out shape %v does not fit %d rows x %d channels", outShape, rows, c)
	}
	if hm {
		outS = []int{1, c / headDim, rows, headDim}
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outS, mlx.Float32); err != nil {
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
	}{{"C", c}, {"K", kernel}, {"H", heads}, {"ROWS", rows}} {
		if err := cfg.AddTemplateArgInt(ta.n, ta.v); err != nil {
			return nil, nil, err
		}
	}
	if err := cfg.AddTemplateArgBool("HM", hm); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(x.Dtype())); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddTemplateArgDtype("W", mlx.Dtype(stat.Dtype())); err != nil {
		return nil, nil, err
	}
	outs, err := k.Apply([]*mlx.Array{x.(*mlx.Array), state.(*mlx.Array), stat.(*mlx.Array), dyn.(*mlx.Array),
		m.o.scalar(denom).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step: %w", err)
	}
	return outs[0], outs[1], nil
}

// messageNorm is the message gate's input: the unweighted RMS norm of x and
// of the message, concatenated. Both are [1, 1, H]; out is [1, 1, 2H] fp32.
func (m *Model) messageNorm(x, msg tensor.Array, eps float32) (tensor.Array, error) {
	shape := x.Shape()
	if len(shape) != 3 || shape[0] != 1 || shape[1] < 1 {
		return nil, fmt.Errorf("inkling2: message norm needs [1,rows,H], got %v", shape)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	k, err := m.rowKernel(&msgNormKernel, "message_norm",
		[]string{"x", "msg", "eps"}, []string{"out"}, messageNormSource)
	if err != nil {
		return nil, err
	}
	h := shape[2]
	tg := rowThreads(h)
	rows := shape[0] * shape[1]
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg([]int{1, rows, 2 * h}, mlx.Float32); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(rows*tg, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(tg, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("H", h); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("TG", tg); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(x.Dtype())); err != nil {
		return nil, err
	}
	outs, err := k.Apply([]*mlx.Array{x.(*mlx.Array), msg.(*mlx.Array), m.o.scalar(eps).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: message norm: %w", err)
	}
	return outs[0], nil
}

// messageGate mixes a hidden state with its message from the gate's
// up-projection: both is [1, 1, 2H] (forget first), x and msg are [1, 1, H].
func (m *Model) messageGate(both, x, msg tensor.Array) (tensor.Array, error) {
	h := x.Shape()[2]
	n := x.Size()
	if both.Size() != 2*n {
		return nil, fmt.Errorf("inkling2: message gate: %d gate values for %d hidden", both.Size(), n)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	k, err := m.rowKernel(&msgGateKernel, "message_gate",
		[]string{"both", "x", "msg"}, []string{"out"}, messageGateSource)
	if err != nil {
		return nil, err
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg([]int{1, x.Shape()[1], h}, mlx.Float32); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(n, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("H", h); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgInt("N", n); err != nil {
		return nil, err
	}
	outs, err := k.Apply([]*mlx.Array{both.(*mlx.Array), x.(*mlx.Array), msg.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: message gate: %w", err)
	}
	return outs[0], nil
}

// messageGateForward runs the gate projections on the concatenated norm
// (cat is [1, 1, 2H]) and applies the mix kernel. x and msg are [1, 1, H].
func (m *Model) messageGateForward(g *messageGateWeights, cat, x, msg tensor.Array) (tensor.Array, error) {
	rank, err := g.down.Forward(cat, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate down_proj: %w", err)
	}
	defer rank.Free()
	both, err := g.up.Forward(rank, m.b, m.s)
	if err != nil {
		return nil, fmt.Errorf("gate up projections: %w", err)
	}
	defer both.Free()
	return m.messageGate(both, x, msg)
}

// convStepMix is convStepOut for one token whose input is the routing-
// weighted sum of the experts' rows: xs is [1, P, 1, C] (or [P, C]) float32,
// mixW [1, P] float32, state [1, kernel-1, C], res [1, 1, C] or nil.
func (m *Model) convStepMix(xs, mixW, weight, state, res tensor.Array, kernel int, dt tensor.Dtype) (tensor.Array, tensor.Array, error) {
	p := mixW.Size()
	if xs.Dtype() != tensor.Float32 || mixW.Dtype() != tensor.Float32 || state == nil || p == 0 || xs.Size()%p != 0 {
		return nil, nil, fmt.Errorf("inkling2: conv mix needs fp32 rows, weights and a state")
	}
	c := xs.Size() / p
	if st := state.Shape(); len(st) != 3 || st[1] != kernel-1 || st[2] != c {
		return nil, nil, fmt.Errorf("inkling2: conv mix state %v does not fit kernel %d x %d", st, kernel, c)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil, err
	}
	k, err := m.rowKernel(&convMixKernel, "conv_step_mix",
		[]string{"xs", "mixW", "state", "weight", "resIn", "denom"}, []string{"out", "nextState"}, convStepMixSource)
	if err != nil {
		return nil, nil, err
	}
	hasRes := res != nil
	if !hasRes {
		if res, err = m.zeroVec(c); err != nil {
			return nil, nil, err
		}
	} else if res.Size() != c {
		return nil, nil, fmt.Errorf("inkling2: conv mix residual %v does not fit %d channels", res.Shape(), c)
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg([]int{1, 1, c}, mlx.Dtype(dt)),
		cfg.AddOutputArg([]int{1, kernel - 1, c}, mlx.Float32),
		cfg.SetGrid(c, 1, 1),
		cfg.SetThreadGroup(256, 1, 1),
		cfg.AddTemplateArgInt("C", c),
		cfg.AddTemplateArgInt("K", kernel),
		cfg.AddTemplateArgInt("P", p),
		cfg.AddTemplateArgBool("RES", hasRes),
		cfg.AddTemplateArgDtype("W", mlx.Dtype(weight.Dtype())),
		cfg.AddTemplateArgDtype("OutT", mlx.Dtype(dt)),
	} {
		if err != nil {
			return nil, nil, err
		}
	}
	denom := float32(1.0 / math.Sqrt(float64(kernel+1)))
	outs, err := k.Apply([]*mlx.Array{xs.(*mlx.Array), mixW.(*mlx.Array), state.(*mlx.Array), weight.(*mlx.Array),
		res.(*mlx.Array), m.o.scalar(denom).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, nil, fmt.Errorf("inkling2: conv mix: %w", err)
	}
	return outs[0], outs[1], nil
}

// relBias is the one-query mask of relativeBiasTensorPos in one kernel:
// rel [.., H*D] float32, scale [H, D], tau [1], proj [D, R], idx [1, 1, 1,
// N] int32, inRange and band [1, 1, 1, N] float32. Returns [1, H, 1, N].
func (m *Model) relBias(rel, scale, tau, proj, idx, inRange, band tensor.Array, threshold float32) (tensor.Array, error) {
	ss, ps := scale.Shape(), proj.Shape()
	if len(ss) != 2 || len(ps) != 2 || ps[0] != ss[1] || rel.Size() != ss[0]*ss[1] || rel.Dtype() != tensor.Float32 ||
		tau.Size() != 1 || tau.Dtype() != tensor.Float32 {
		return nil, fmt.Errorf("inkling2: rel bias shapes rel %v scale %v proj %v", rel.Shape(), ss, ps)
	}
	h, d, r, n := ss[0], ss[1], ps[1], idx.Size()
	if inRange.Size() != n || band.Size() != n || idx.Dtype() != tensor.Int32 {
		return nil, fmt.Errorf("inkling2: rel bias masks %v/%v for %d keys", inRange.Shape(), band.Shape(), n)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	k, err := m.rowKernel(&relBiasKernel, "rel_bias",
		[]string{"rel", "scale", "thresh", "tau", "proj", "idx", "inRange", "band"}, []string{"out"}, relBiasSource)
	if err != nil {
		return nil, err
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg([]int{1, h, 1, n}, mlx.Float32),
		cfg.SetGrid(h*n, 1, 1),
		cfg.SetThreadGroup(256, 1, 1),
		cfg.AddTemplateArgInt("H", h),
		cfg.AddTemplateArgInt("D", d),
		cfg.AddTemplateArgInt("R", r),
		cfg.AddTemplateArgInt("N", n),
		cfg.AddTemplateArgDtype("ST", mlx.Dtype(scale.Dtype())),
		cfg.AddTemplateArgDtype("PT", mlx.Dtype(proj.Dtype())),
	} {
		if err != nil {
			return nil, err
		}
	}
	outs, err := k.Apply([]*mlx.Array{rel.(*mlx.Array), scale.(*mlx.Array), m.o.scalar(threshold).(*mlx.Array), tau.(*mlx.Array),
		proj.(*mlx.Array), idx.(*mlx.Array), inRange.(*mlx.Array), band.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: rel bias: %w", err)
	}
	return outs[0], nil
}

// fusedMessageGate is the whole message gate for one token in two kernels,
// or an error when the shapes or weights do not fit them: x and msg are
// [1, 1, H] float32 and both projections full precision without bias.
func (m *Model) fusedMessageGate(g *messageGateWeights, x, msg tensor.Array, eps float32) (tensor.Array, error) {
	xs := x.Shape()
	if len(xs) != 3 || xs[0] != 1 || xs[1] != 1 || x.Dtype() != tensor.Float32 || msg.Dtype() != tensor.Float32 {
		return nil, fmt.Errorf("inkling2: fused message gate needs one fp32 row")
	}
	up := g.up.WT()
	if g.downRows == nil || up == nil || g.up.Bias() != nil || g.down.Bias() != nil {
		return nil, fmt.Errorf("inkling2: fused message gate needs full-precision projections")
	}
	h := xs[2]
	rank := g.downRows.Shape()[0]
	if g.downRows.Shape()[1] != 2*h || up.Shape()[0] != rank || up.Shape()[1] != 2*h {
		return nil, fmt.Errorf("inkling2: fused message gate: weights %v / %v for hidden %d", g.downRows.Shape(), up.Shape(), h)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	down, err := m.rowKernel(&msgDownKernel, "message_down",
		[]string{"x", "msg", "w", "eps"}, []string{"out"}, messageDownSource)
	if err != nil {
		return nil, err
	}
	mix, err := m.rowKernel(&msgUpMixKernel, "message_up_mix",
		[]string{"rank", "w", "x", "msg"}, []string{"out"}, messageUpMixSource)
	if err != nil {
		return nil, err
	}
	const tg = 256
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg([]int{rank}, mlx.Float32),
		cfg.SetGrid(rank*tg, 1, 1),
		cfg.SetThreadGroup(tg, 1, 1),
		cfg.AddTemplateArgInt("H", h),
		cfg.AddTemplateArgInt("TG", tg),
		cfg.AddTemplateArgDtype("W", mlx.Dtype(g.downRows.Dtype())),
		cfg.AddTemplateArgBool("V4", h%4 == 0 && g.downRows.Dtype() == tensor.BFloat16),
	} {
		if err != nil {
			return nil, err
		}
	}
	outs, err := down.Apply([]*mlx.Array{x.(*mlx.Array), msg.(*mlx.Array), g.downRows.(*mlx.Array), m.o.scalar(eps).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: message down: %w", err)
	}
	r := outs[0]
	defer r.Free()

	cfg2 := mlx.NewMetalKernelConfig()
	defer cfg2.Free()
	for _, err := range []error{
		cfg2.AddOutputArg([]int{1, 1, h}, mlx.Float32),
		cfg2.SetGrid(h, 1, 1),
		cfg2.SetThreadGroup(min(h, 256), 1, 1),
		cfg2.AddTemplateArgInt("H", h),
		cfg2.AddTemplateArgInt("R", rank),
		cfg2.AddTemplateArgDtype("W", mlx.Dtype(up.Dtype())),
	} {
		if err != nil {
			return nil, err
		}
	}
	outs, err = mix.Apply([]*mlx.Array{r, up.(*mlx.Array), x.(*mlx.Array), msg.(*mlx.Array)}, cfg2, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: message up mix: %w", err)
	}
	return outs[0], nil
}

// biasGather builds the additive mask for rows query rows: bank is
// [1, rows, H, R] (the mixed relative logits per row), idx [1, 1, rows, N]
// int32 selects each key's column, inRange [1, 1, rows, N] zeroes keys
// outside the bank, band [1, 1, rows, N] is the causal/window mask. Returns
// [1, H, rows, N].
func (m *Model) biasGather(bank, idx, inRange, band tensor.Array) (tensor.Array, error) {
	bs, is := bank.Shape(), idx.Shape()
	if len(bs) != 4 || len(is) != 4 || is[0] != 1 || is[1] != 1 || is[2] != bs[1] {
		return nil, fmt.Errorf("inkling2: bias gather: bank %v with idx %v", bs, is)
	}
	rows, h, r, n := bs[1], bs[2], bs[3], is[3]
	if inRange.Size() != rows*n || band.Size() != rows*n {
		return nil, fmt.Errorf("inkling2: bias gather: mask sizes %v/%v for %d keys", inRange.Shape(), band.Shape(), n)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	k, err := m.rowKernel(&biasGatherKern, "bias_gather",
		[]string{"bank", "idx", "inRange", "band"}, []string{"out"}, biasGatherSource)
	if err != nil {
		return nil, err
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg([]int{1, h, rows, n}, mlx.Float32); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(rows*h*n, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, err
	}
	for _, ta := range []struct {
		n string
		v int
	}{{"H", h}, {"R", r}, {"N", n}, {"ROWS", rows}} {
		if err := cfg.AddTemplateArgInt(ta.n, ta.v); err != nil {
			return nil, err
		}
	}
	outs, err := k.Apply([]*mlx.Array{bank.(*mlx.Array), idx.(*mlx.Array), inRange.(*mlx.Array), band.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: bias gather: %w", err)
	}
	return outs[0], nil
}

// zeroVec returns a cached all-zeros [c] float32 vector, the neutral
// residual for the conv kernels.
func (m *Model) zeroVec(c int) (tensor.Array, error) {
	if a, ok := m.o.zeroVecs[c]; ok {
		return a, nil
	}
	z, err := m.b.Zeros([]int{c}, tensor.Float32, m.s)
	if err != nil {
		return nil, err
	}
	if err := z.Eval(); err != nil {
		z.Free()
		return nil, err
	}
	if m.o.zeroVecs == nil {
		m.o.zeroVecs = map[int]tensor.Array{}
	}
	m.o.zeroVecs[c] = z
	return z, nil
}
