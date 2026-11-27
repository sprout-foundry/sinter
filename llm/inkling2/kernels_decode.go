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
// x [C] dtype T, state [K-1, C] float32, weight [C, K] dtype W (the [C, K, 1]
// tensor flattened), res [C] float32, denom [1];
// out [C] dtype OutT, nextState [K-1, C] float32.
//
// With RES, out also carries the block residual: the layer adds it right
// after, so folding it here saves the add. OutT lets the post-MLP conv emit
// the layer's output dtype directly.
const convStepSource = `
    uint c = thread_position_in_grid.x;
    if (c >= C) {
        return;
    }
    float xv = float(x[c]);
    float acc = 0.0f;
    for (int j = 0; j < K; j++) {
        float tap = j == K - 1 ? xv : state[j * C + c];
        acc += float(weight[c * K + j]) * tap;
    }
    float r = RES ? res[c] : 0.0f;
    out[c] = OutT((acc + xv) * denom[0] + r);
    for (int j = 0; j < K - 1; j++) {
        nextState[j * C + c] = j + 1 < K - 1 ? state[(j + 1) * C + c] : xv;
    }
`

// dynConvStepSource is the dynamic short convolution for one token: the taps
// are a static per-channel bank plus per-token, per-head weights, and the
// result carries the residual and the 1/sqrt(2K+1) scale.
//
// x [C] dtype T, state [K-1, C] float32, stat [K, C] dtype W, dyn [H, K]
// float32, denom [1]; out [C] float32, nextState [K-1, C] float32.
// C is a multiple of H.
const dynConvStepSource = `
    uint c = thread_position_in_grid.x;
    if (c >= C) {
        return;
    }
    uint h = c / (C / H);
    float xv = float(x[c]);
    float acc = 0.0f;
    for (int j = 0; j < K; j++) {
        float tap = j == 0 ? xv : state[(K - 1 - j) * C + c];
        acc += (float(stat[j * C + c]) + dyn[h * K + j]) * tap;
    }
    out[c] = (acc + xv) * denom[0];
    for (int j = 0; j < K - 1; j++) {
        nextState[j * C + c] = j + 1 < K - 1 ? state[(j + 1) * C + c] : xv;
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

// biasGatherSource builds the additive attention mask for one query from
// each head's relative-bias row: the bank column at each key's distance,
// zeroed outside the bank, plus the band mask.
//
// bank [H, R] float32, idx [N] int32, inRange [N] float32, band [N] float32;
// out [H, N] float32.
const biasGatherSource = `
    size_t i = thread_position_in_grid.x;
    if (i >= N * H) {
        return;
    }
    size_t n = i % N;
    size_t h = i / N;
    out[i] = bank[h * R + idx[n]] * inRange[n] + band[n];
`

var (
	convStepKernel *mlx.MetalKernel
	dynConvKernel  *mlx.MetalKernel
	msgNormKernel  *mlx.MetalKernel
	msgGateKernel  *mlx.MetalKernel
	biasGatherKern *mlx.MetalKernel
)

// convStep runs the static short conv for one token. x is [1, 1, C]; state
// is [1, K-1, C] float32 or nil for a cold start; weight is [C, K, 1]. With
// res, the block residual is folded into the output. Returns out [1, 1, C]
// float32 and the shifted window [1, K-1, C].
func (m *Model) convStep(x, weight, state, res tensor.Array, kernel int, outShape []int) (tensor.Array, tensor.Array, error) {
	return m.convStepOut(x, weight, state, res, kernel, tensor.Float32, outShape)
}

// convStepOut is convStep with the output cast to dtype dt; outShape, when
// given, declares the output's shape (same size as x's).
func (m *Model) convStepOut(x, weight, state, res tensor.Array, kernel int, dt tensor.Dtype, outShape []int) (tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	if len(shape) != 3 || shape[1] != 1 {
		return nil, nil, fmt.Errorf("inkling2: conv step needs [1,1,C], got %v", shape)
	}
	c := shape[2]
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil, err
	}
	k, err := m.rowKernel(&convStepKernel, "conv_step",
		[]string{"x", "state", "weight", "res", "denom"}, []string{"out", "nextState"}, convStepSource)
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
	if res == nil {
		if res, err = m.zeroVec(c); err != nil {
			return nil, nil, err
		}
	}

	denom := float32(1.0 / math.Sqrt(float64(kernel+1)))
	if outShape == nil {
		outShape = []int{1, 1, c}
	} else if shapeProd(outShape) != c {
		return nil, nil, fmt.Errorf("inkling2: conv step out shape %v does not fit %d channels", outShape, c)
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outShape, mlx.Dtype(dt)); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddOutputArg([]int{1, kernel - 1, c}, mlx.Float32); err != nil {
		return nil, nil, err
	}
	if err := cfg.SetGrid(c, 1, 1); err != nil {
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
	if err := cfg.AddTemplateArgBool("RES", res != nil); err != nil {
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

// dynConvStep runs the dynamic short conv for one token. x is [1, 1, C];
// stat is [K, C]; dyn is [1, 1, H*K] (per-token taps); state is [1, K-1, C].
func (m *Model) dynConvStep(x, stat, dyn, state tensor.Array, kernel, heads int, outShape []int) (tensor.Array, tensor.Array, error) {
	shape := x.Shape()
	if len(shape) != 3 || shape[1] != 1 {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step needs [1,1,C], got %v", shape)
	}
	c := shape[2]
	if c%heads != 0 || dyn.Size() != heads*kernel {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step: %d channels, %d heads, taps %v", c, heads, dyn.Shape())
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
	if outShape == nil {
		outShape = []int{1, 1, c}
	} else if shapeProd(outShape) != c {
		return nil, nil, fmt.Errorf("inkling2: dyn conv step out shape %v does not fit %d channels", outShape, c)
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg(outShape, mlx.Float32); err != nil {
		return nil, nil, err
	}
	if err := cfg.AddOutputArg([]int{1, kernel - 1, c}, mlx.Float32); err != nil {
		return nil, nil, err
	}
	if err := cfg.SetGrid(c, 1, 1); err != nil {
		return nil, nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, nil, err
	}
	for _, ta := range []struct {
		n string
		v int
	}{{"C", c}, {"K", kernel}, {"H", heads}} {
		if err := cfg.AddTemplateArgInt(ta.n, ta.v); err != nil {
			return nil, nil, err
		}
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
	if len(shape) != 3 || shape[1] != 1 {
		return nil, fmt.Errorf("inkling2: message norm needs [1,1,H], got %v", shape)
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
	if err := cfg.AddOutputArg([]int{1, 1, 2 * h}, mlx.Float32); err != nil {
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
	if err := cfg.AddOutputArg([]int{1, 1, h}, mlx.Float32); err != nil {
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

// biasGather builds one query's additive mask: bank is [H, R] (the mixed
// relative logits), idx [N] int32 selects each key's column, inRange [N]
// zeroes keys outside the bank, band [N] is the causal/window mask. Returns
// [1, H, 1, N].
func (m *Model) biasGather(bank, idx, inRange, band tensor.Array) (tensor.Array, error) {
	h := bank.Shape()[1]
	r := bank.Shape()[3]
	n := idx.Size()
	if inRange.Size() != n || band.Size() != n {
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
	if err := cfg.AddOutputArg([]int{1, h, 1, n}, mlx.Float32); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(h*n, 1, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(256, 1, 1); err != nil {
		return nil, err
	}
	for _, ta := range []struct {
		n string
		v int
	}{{"H", h}, {"R", r}, {"N", n}} {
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
