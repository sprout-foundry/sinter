//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen35

import (
	"fmt"
	"math"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// gatedDeltaNet implements the Gated DeltaNet linear-attention block used by
// Qwen3.5 hybrid layers. Unlike full attention, it maintains a fixed-size
// recurrent state (no KV cache growth with sequence length):
//
//	qkv = in_proj_qkv(x)                 [B, S, key_dim*2 + value_dim]
//	z   = in_proj_z(x)                   [B, S, value_dim]
//	b   = in_proj_b(x)                   [B, S, Hv]
//	a   = in_proj_a(x)                   [B, S, Hv]
//	conv = silu(conv1d(concat(conv_state, qkv)))   depthwise, kernel=4
//	q,k,v = split(conv)
//	q = rms_norm(q) * inv_scale^2 ; k = rms_norm(k) * inv_scale
//	beta = sigmoid(b)
//	g = exp(-exp(A_log) * softplus(a + dt_bias))
//	y, state = gated_delta_update(q, k, v, g, beta, state)
//	out = out_proj(rms_norm_gated(y, z))
type gatedDeltaNet struct {
	// Projections (shared llm.Linear: full-precision or quantized).
	//
	// inProj is the four input projections merged into one wide matmul
	// (qkv, z, b, a — in that order). All four read the same x, so one wide
	// kernel replaces four narrow ones at decode shape; measured worth ~3%
	// decode throughput, bit-identical output. inProjQKV/inProjZ/inProjB/
	// inProjA stay nil when the merge succeeds and remain the fallback when
	// it cannot (mixed quantization across the four, or differing quant
	// parameters).
	inProj    *llm.Linear  // [hidden, convDim + valueDim + 2*numV]
	inProjQKV *llm.Linear  // [hidden, key_dim*2 + value_dim]
	inProjZ   *llm.Linear  // [hidden, value_dim]
	inProjB   *llm.Linear  // [hidden, Hv]
	inProjA   *llm.Linear  // [hidden, Hv]
	outProj   *llm.Linear  // [value_dim, hidden]
	conv1d    tensor.Array // [conv_dim, kernel, 1] (groups = conv_dim, depthwise)

	norm tensor.Array // [head_v_dim] — RMSNorm weight for the gated output norm

	ALog   tensor.Array // [Hv] — log decay constant (fp32, NOT quantized)
	DTBias tensor.Array // [Hv] — decay bias (ones)

	keyDim   int
	valueDim int
	numK     int // linear_num_key_heads
	numV     int // linear_num_value_heads
	headDim  int // linear_key_head_dim
	headV    int // linear_value_head_dim
	convDim  int
	convK    int // linear_conv_kernel_dim
}

func newGatedDeltaNet(cfg llm.ModelConfig) *gatedDeltaNet {
	keyDim := cfg.LinearNumKeyHeads * cfg.LinearKeyHeadDim
	valueDim := cfg.LinearNumValueHeads * cfg.LinearValueHeadDim
	return &gatedDeltaNet{
		keyDim:   keyDim,
		valueDim: valueDim,
		numK:     cfg.LinearNumKeyHeads,
		numV:     cfg.LinearNumValueHeads,
		headDim:  cfg.LinearKeyHeadDim,
		headV:    cfg.LinearValueHeadDim,
		convDim:  keyDim*2 + valueDim,
		convK:    cfg.LinearConvKernelDim,
	}
}

// free releases all arrays owned by the block.
func (g *gatedDeltaNet) free() {
	for _, l := range []*llm.Linear{g.inProj, g.inProjQKV, g.inProjZ, g.inProjB, g.inProjA, g.outProj} {
		if l != nil {
			l.Free()
		}
	}
	g.conv1d.Free()
	g.norm.Free()
	g.ALog.Free()
	g.DTBias.Free()
}

// loadWeights loads the linear_attn.* tensors for a layer. Name is the
// per-layer prefix WITHOUT the trailing ".linear_attn" (e.g.
// "model.language_model.layers.0"). lora is the parsed adapter (nil = no
// merge); mergedClasses records which LoRA classes were actually applied.
func (g *gatedDeltaNet) loadWeights(sf *llm.SafetensorsFile, name string, b tensor.Backend, s tensor.Stream, quant *llm.QuantConfig, lora *llm.LoraAdapter, mergedClasses map[string]bool) error {
	// name is the full linear_attn key prefix (e.g.
	// "language_model.model.layers.0.linear_attn").
	load := func(name string) (*llm.Linear, error) {
		l, err := llm.LoadLinearLora(sf, name, b, s, quant, lora)
		if err != nil {
			return nil, err
		}
		if l != nil {
			mergedClasses["linear_attn"] = true
		}
		return l, nil
	}
	var err error
	if g.inProjQKV, err = load(name + ".in_proj_qkv.weight"); err != nil {
		return fmt.Errorf("in_proj_qkv: %w", err)
	}
	if g.inProjZ, err = load(name + ".in_proj_z.weight"); err != nil {
		return fmt.Errorf("in_proj_z: %w", err)
	}
	if g.inProjB, err = load(name + ".in_proj_b.weight"); err != nil {
		return fmt.Errorf("in_proj_b: %w", err)
	}
	if g.inProjA, err = load(name + ".in_proj_a.weight"); err != nil {
		return fmt.Errorf("in_proj_a: %w", err)
	}
	if g.outProj, err = load(name + ".out_proj.weight"); err != nil {
		return fmt.Errorf("out_proj: %w", err)
	}

	// Merge the four input projections into one wide matmul. They all read
	// the same x, so one kernel replaces four at decode shape. MergeLinears
	// declines (leaving the four in place) when they cannot share a kernel.
	// The merged wide matmul is a decode-throughput optimization (+~3%) that
	// concatenates the four quantized projections and slices the result back
	// apart. The GGML backend's quantized concat/view path does not preserve
	// logical shapes correctly (it promotes to 4-D and the slice view then
	// trips ggml's nbytes assert), so skip the merge there and keep the four
	// projections separate via the inProjections fallback. MLX keeps the merge.
	if _, ggmlQuant := b.(llm.GGMLQuantizer); !ggmlQuant {
		if merged, mErr := llm.MergeLinears(b, s, g.inProjQKV, g.inProjZ, g.inProjB, g.inProjA); mErr == nil {
			g.inProj = merged
			for _, l := range []*llm.Linear{g.inProjQKV, g.inProjZ, g.inProjB, g.inProjA} {
				l.Free()
			}
			g.inProjQKV, g.inProjZ, g.inProjB, g.inProjA = nil, nil, nil, nil
		}
	}

	// conv1d.weight: [conv_dim, kernel, 1] (sanitized MLX layout, depthwise).
	// Raw-HF exports store PyTorch layout [conv_dim, 1, kernel] — the kernel
	// axis is last. MLX Conv1D expects [C_out, kernel, C_in/groups], so
	// transpose the raw layout to the sanitized one (mlx-community
	// conversions ship it already transposed).
	if g.conv1d, err = sf.Get(name+".conv1d.weight", b, s); err != nil {
		return fmt.Errorf("conv1d: %w", err)
	}
	shape := g.conv1d.Shape()
	if len(shape) == 3 && shape[1] == 1 && shape[2] > 1 {
		convT, tErr := b.TransposeAxes(g.conv1d, []int{0, 2, 1}, s)
		if tErr != nil {
			g.conv1d.Free()
			return fmt.Errorf("transpose conv1d: %w", tErr)
		}
		if err := convT.Eval(); err != nil {
			convT.Free()
			g.conv1d.Free()
			return fmt.Errorf("eval conv1d transpose: %w", err)
		}
		g.conv1d.Free()
		g.conv1d = convT
	}
	if err := g.conv1d.Eval(); err != nil {
		return fmt.Errorf("eval conv1d: %w", err)
	}

	// norm.weight: [head_v_dim] — the gated output RMSNorm.
	if g.norm, err = sf.Get(name+".norm.weight", b, s); err != nil {
		return fmt.Errorf("norm: %w", err)
	}

	// A_log and dt_bias are tiny [Hv] buffers; never quantized, always fp32.
	if g.ALog, err = sf.Get(name+".A_log", b, s); err != nil {
		return fmt.Errorf("A_log: %w", err)
	}
	if err := g.ALog.Eval(); err != nil {
		return fmt.Errorf("eval A_log: %w", err)
	}
	if g.DTBias, err = sf.Get(name+".dt_bias", b, s); err != nil {
		return fmt.Errorf("dt_bias: %w", err)
	}
	if err := g.DTBias.Eval(); err != nil {
		return fmt.Errorf("eval dt_bias: %w", err)
	}
	return nil
}

// inProjections runs the four input projections that all read the same x:
// qkv, z, b and a, in that order. When the block was loaded with a merged
// inProj this is one wide matmul plus constant-bounded slices; otherwise it
// is four separate projections. The caller owns the returned arrays.
//
// Constant-bounded Slices, NOT SplitAxis: the compiled decode trace runs on
// shape-undefined placeholders, and Split infers output shapes from the
// input's axis length, which is undefined there.
func (g *gatedDeltaNet) inProjections(x tensor.Array, b tensor.Backend, s tensor.Stream) (qkv, z, bOut, a tensor.Array, err error) {
	if g.inProj == nil {
		if qkv, err = g.inProjQKV.Forward(x, b, s); err != nil {
			return nil, nil, nil, nil, fmt.Errorf("in_proj_qkv: %w", err)
		}
		if z, err = g.inProjZ.Forward(x, b, s); err != nil {
			qkv.Free()
			return nil, nil, nil, nil, fmt.Errorf("in_proj_z: %w", err)
		}
		if bOut, err = g.inProjB.Forward(x, b, s); err != nil {
			qkv.Free()
			z.Free()
			return nil, nil, nil, nil, fmt.Errorf("in_proj_b: %w", err)
		}
		if a, err = g.inProjA.Forward(x, b, s); err != nil {
			qkv.Free()
			z.Free()
			bOut.Free()
			return nil, nil, nil, nil, fmt.Errorf("in_proj_a: %w", err)
		}
		return qkv, z, bOut, a, nil
	}

	all, err := g.inProj.Forward(x, b, s)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("in_proj: %w", err)
	}
	defer all.Free()

	shape := all.Shape()
	slice := func(from, to int) (tensor.Array, error) {
		// Leading axes keep their full extent: start 0, stop shape[i].
		start := make([]int, len(shape))
		stop := make([]int, len(shape))
		copy(stop, shape)
		start[len(shape)-1] = from
		stop[len(shape)-1] = to
		strides := make([]int, len(shape))
		for i := range strides {
			strides[i] = 1
		}
		return b.Slice(all, start, stop, strides, s)
	}
	zFrom := g.convDim
	bFrom := zFrom + g.valueDim
	aFrom := bFrom + g.numV
	if qkv, err = slice(0, zFrom); err != nil {
		return nil, nil, nil, nil, fmt.Errorf("in_proj slice qkv: %w", err)
	}
	if z, err = slice(zFrom, bFrom); err != nil {
		qkv.Free()
		return nil, nil, nil, nil, fmt.Errorf("in_proj slice z: %w", err)
	}
	if bOut, err = slice(bFrom, aFrom); err != nil {
		qkv.Free()
		z.Free()
		return nil, nil, nil, nil, fmt.Errorf("in_proj slice b: %w", err)
	}
	if a, err = slice(aFrom, aFrom+g.numV); err != nil {
		qkv.Free()
		z.Free()
		bOut.Free()
		return nil, nil, nil, nil, fmt.Errorf("in_proj slice a: %w", err)
	}
	return qkv, z, bOut, a, nil
}

// forward runs the DeltaNet block over a sequence of hidden states.
// cache holds the fixed-size recurrent state (State [B,Hv,Dv,Dk] and
// ConvState [B, convK-1, convDim]); it is populated on prefill and updated
// in place per token on decode. When cache is nil the block is stateless
// (used by the parity path for full-sequence re-encode).
func (g *gatedDeltaNet) forward(x tensor.Array, cache *llm.KVCache, layerIdx, seqLen int, b tensor.Backend, s tensor.Stream) (tensor.Array, error) {
	shape := x.Shape()
	B, S := shape[0], shape[1]
	if S == 0 || B == 0 {
		return nil, fmt.Errorf("delta_net: bad input shape %v", x.Shape())
	}

	// The four input projections, merged into one matmul when possible.
	qkv, z, bOut, a, err := g.inProjections(x, b, s)
	if err != nil {
		return nil, err
	}
	defer qkv.Free()
	defer z.Free()
	defer bOut.Free()
	defer a.Free()

	// Convolution: concat cached conv rows with qkv, run depthwise silu-conv.
	var convInput tensor.Array
	var state, convState tensor.Array
	if cache != nil {
		state, convState, err = cache.GetState(layerIdx)
		if err != nil {
			return nil, err
		}
	}

	if convState != nil {
		convInput, err = b.ConcatenateAxis([]tensor.Array{convState, qkv}, 1, s)
		if err != nil {
			return nil, fmt.Errorf("conv concat: %w", err)
		}
		defer convInput.Free()
	} else {
		// First call: pad the conv window with zeros.
		pad, err := b.Zeros([]int{B, g.convK - 1, g.convDim}, qkv.Dtype(), s)
		if err != nil {
			return nil, fmt.Errorf("conv pad: %w", err)
		}
		defer pad.Free()
		convInput, err = b.ConcatenateAxis([]tensor.Array{pad, qkv}, 1, s)
		if err != nil {
			return nil, fmt.Errorf("conv pad concat: %w", err)
		}
		defer convInput.Free()
	}

	convOut, err := b.Conv1D(convInput, g.conv1d, 1, 0, 1, g.convDim, s)
	if err != nil {
		return nil, fmt.Errorf("conv1d: %w", err)
	}
	defer convOut.Free()

	// silu(conv) — the conv output is the "conv feature" gating.
	convAct, err := llm.SiLU(convOut, b, s)
	if err != nil {
		return nil, fmt.Errorf("conv silu: %w", err)
	}
	defer convAct.Free()

	// Split conv output into q, k, v: q/k have numK heads, v has numV heads.
	// conv_out is [B, S, conv_dim]; key_dim is the first chunk.
	qkvSplit, err := b.SplitAxis(convAct, []int{g.keyDim, 2 * g.keyDim}, 2, s)
	if err != nil {
		return nil, fmt.Errorf("conv split: %w", err)
	}
	defer func() {
		for _, a := range qkvSplit {
			a.Free()
		}
	}()
	if len(qkvSplit) != 3 {
		return nil, fmt.Errorf("conv split: expected 3 parts got %d", len(qkvSplit))
	}

	// q/k/v: reshape to [B, S, H, D]
	q2d, err := b.Reshape(qkvSplit[0], []int{B, S, g.numK, g.headDim}, s)
	if err != nil {
		return nil, fmt.Errorf("q reshape: %w", err)
	}
	defer q2d.Free()
	k2d, err := b.Reshape(qkvSplit[1], []int{B, S, g.numK, g.headDim}, s)
	if err != nil {
		return nil, fmt.Errorf("k reshape: %w", err)
	}
	defer k2d.Free()
	v2d, err := b.Reshape(qkvSplit[2], []int{B, S, g.numV, g.headV}, s)
	if err != nil {
		return nil, fmt.Errorf("v reshape: %w", err)
	}
	defer v2d.Free()

	// Scale-normalized q/k (rms_norm with no weight, then scale).
	invScale := 1.0 / sqrt(float64(g.headDim))
	qNorm, err := scaleRMSNorm(q2d, float32(invScale*invScale), b, s)
	if err != nil {
		return nil, fmt.Errorf("q rmsnorm: %w", err)
	}
	defer qNorm.Free()
	kNorm, err := scaleRMSNorm(k2d, float32(invScale), b, s)
	if err != nil {
		return nil, fmt.Errorf("k rmsnorm: %w", err)
	}
	defer kNorm.Free()

	// beta = sigmoid(b); g = exp(-exp(A_log) * softplus(a + dt_bias))
	beta, err := b.Sigmoid(bOut, s)
	if err != nil {
		return nil, fmt.Errorf("beta sigmoid: %w", err)
	}
	defer beta.Free()

	decay, err := decayGate(g.ALog, a, g.DTBias, b, s)
	if err != nil {
		return nil, fmt.Errorf("decay gate: %w", err)
	}
	defer decay.Free()
	// Recurrent update.
	y, newState, err := gatedDeltaUpdate(qNorm, kNorm, v2d, decay, beta, state, b, s)
	if err != nil {
		return nil, fmt.Errorf("gated delta update: %w", err)
	}
	defer y.Free()

	if cache != nil {
		// Persist the new recurrent state + trailing conv rows. The cache
		// takes ownership of both arrays — do not Free them here.
		nKeep := g.convK - 1
		convTail, err := b.Slice(convInput, []int{0, S, 0}, []int{B, S + nKeep, g.convDim}, []int{1, 1, 1}, s)
		if err != nil {
			return nil, fmt.Errorf("conv tail: %w", err)
		}
		if err := cache.StoreState(layerIdx, newState, convTail); err != nil {
			convTail.Free()
			newState.Free()
			return nil, err
		}
	} else {
		// No cache (e.g. single-shot forward) — release the state we own.
		newState.Free()
	}

	// Gated output norm: out = rms_norm(y) * silu(z), then project.
	zReshaped, err := b.Reshape(z, []int{B, S, g.numV, g.headV}, s)
	if err != nil {
		return nil, fmt.Errorf("z reshape: %w", err)
	}
	defer zReshaped.Free()

	out, err := rmsNormGated(y, zReshaped, g.norm, b, s)
	if err != nil {
		return nil, fmt.Errorf("norm gated: %w", err)
	}
	defer out.Free()

	outFlat, err := b.Reshape(out, []int{B, S, g.valueDim}, s)
	if err != nil {
		return nil, fmt.Errorf("out flatten: %w", err)
	}
	defer outFlat.Free()

	return g.outProj.Forward(outFlat, b, s)
}

func sqrt(x float64) float64 { return math.Sqrt(x) }
