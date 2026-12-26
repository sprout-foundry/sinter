//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"math"
	"os"
	"sync"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// nvfp4MatVecSource is a gather matvec over NVFP4 experts for one token:
// y[p] = x(row p) . dequant(W[idx[p]]) for p in 0..P-1, ended by
// nvfp4StoreSource or nvfp4SwigluStoreSource. MLX's gather_qmv moves ~200
// GB/s over the gate_up tensor and ~145 over down at these shapes.
//
// Weights are MLX's layout: w [E, N, K/8] uint32 with two E2M1 nibbles per
// byte (low nibble first), scales [E, N, K/16] uint8 holding E4M3, global
// [E] float32. x is [ROWS, K] in dtype T; row = pair / (P / ROWS). idx is
// [P] int32 or uint32. out is [P, N] in T.
//
// The grid is 1-D: (N/BN)*P*64 threads in 64-thread groups, tile fastest.
// Custom kernels get no threadgroup memory, so everything stays in
// registers.
const nvfp4MatVecSource = `
  constexpr int WORDS = VPT / 8;
  constexpr int NG = VPT / 16;
  constexpr int RPP = 32 / LPR;
  constexpr int STEP = VPT * LPR;
  constexpr int WROW = K / 8;
  constexpr int GROW = K / 16;
  constexpr float INV_ENC = 1.0f / (448.0f * 6.0f);

  const int simd_lane = thread_index_in_simdgroup;
  const int sub = simd_lane % LPR;
  const int slot = simd_lane / LPR;
  const int tg = threadgroup_position_in_grid.x;
  const int tile = MIX ? tg : tg % (N / BN);
  const int pair = MIX ? int(simdgroup_index_in_threadgroup) : tg / (N / BN);
  const int row0 = tile * BN + (MIX ? 0 : int(simdgroup_index_in_threadgroup) * ROWS_PER_SIMD) + slot * R;

  const uint e = uint(idx[pair]);
  const device uint32_t* we = w + (size_t)e * N * WROW;
  const device uint8_t* se = scales + (size_t)e * N * GROW;
  const device T* xp = x + (size_t)(pair / (P / ROWS)) * K;
  const float g = global[e] * INV_ENC;

  float result[R] = {0};
  for (int kk = 0; kk < K; kk += STEP) {
    // A lane's VPT values are all inside K or all past its end.
    if (kk + sub * VPT + VPT > K) {
      break;
    }
    float xv[VPT];
    const device T* xc = xp + kk + sub * VPT;
    #pragma unroll
    for (int i = 0; i < VPT; i++) { xv[i] = float(xc[i]); }

    #pragma unroll
    for (int r = 0; r < R; r++) {
      const int row = row0 + r;
      const device uint32_t* wr = we + (size_t)row * WROW + kk / 8 + sub * WORDS;
      float acc[NG] = {0};
      #pragma unroll
      for (int wi = 0; wi < WORDS; wi++) {
        // Eight nibbles -> four half2 via the E2M1 exponent/mantissa bit
        // placement, sign included, scaled by 2^14 back to value. v0 holds
        // nibbles {0, 4}, v1 {1, 5}, v2 {2, 6}, v3 {3, 7}.
        const uint q = wr[wi];
        half2 v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12));
        half2 v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8));
        half2 v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4));
        half2 v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u));
        float2 f0 = float2(v0) * 16384.0f;
        float2 f1 = float2(v1) * 16384.0f;
        float2 f2 = float2(v2) * 16384.0f;
        float2 f3 = float2(v3) * 16384.0f;
        const int i0 = wi * 8;
        acc[i0 / 16] += xv[i0 + 0] * f0.x + xv[i0 + 4] * f0.y + xv[i0 + 1] * f1.x + xv[i0 + 5] * f1.y +
                        xv[i0 + 2] * f2.x + xv[i0 + 6] * f2.y + xv[i0 + 3] * f3.x + xv[i0 + 7] * f3.y;
      }
      // One E4M3 scale per 16-value group the lane covers.
      #pragma unroll
      for (int gi = 0; gi < NG; gi++) {
        uint32_t sb = se[(size_t)row * GROW + (kk + sub * VPT) / 16 + gi];
        uint32_t sign = (sb & 0x80u) << 24;
        uint32_t E = (sb >> 3) & 0xFu;
        uint32_t M = sb & 0x07u;
        float sv;
        if (E == 0) {
          sv = as_type<float>(sign | (118u << 23)) * float(M);
        } else {
          sv = as_type<float>(sign | ((E + 120u) << 23) | (M << 20));
        }
        result[r] += acc[gi] * sv * g;
      }
    }
  }
  // Sum each row over its LPR lanes; sub-lane 0 holds the total.
  #pragma unroll
  for (int r = 0; r < R; r++) {
    for (int off = LPR / 2; off > 0; off /= 2) {
      result[r] += simd_shuffle_xor(result[r], off);
    }
  }
`

// mxfp8MatVecSource is nvfp4MatVecSource for MXFP8 experts: w [E, N, K/4]
// uint32 holding four E4M3 bytes (lowest first), scales [E, N, K/32] uint8
// holding E8M0, no global scale. The E4M3 decode is MLX's: the byte's low
// seven bits shifted into a half, times 256.
const mxfp8MatVecSource = `
  constexpr int WORDS = VPT / 4;
  constexpr int NG = VPT < 32 ? 1 : VPT / 32;
  constexpr int STEP = VPT * LPR;
  constexpr int WROW = K / 4;
  constexpr int GROW = K / 32;

  const int simd_lane = thread_index_in_simdgroup;
  const int sub = simd_lane % LPR;
  const int slot = simd_lane / LPR;
  const int tg = threadgroup_position_in_grid.x;
  const int tile = MIX ? tg : tg % (N / BN);
  const int pair = MIX ? int(simdgroup_index_in_threadgroup) : tg / (N / BN);
  const int row0 = tile * BN + (MIX ? 0 : int(simdgroup_index_in_threadgroup) * ROWS_PER_SIMD) + slot * R;

  const uint e = uint(idx[pair]);
  const device uint32_t* we = w + (size_t)e * N * WROW;
  const device uint8_t* se = scales + (size_t)e * N * GROW;
  const device T* xp = x + (size_t)(pair / (P / ROWS)) * K;

  float result[R] = {0};
  for (int kk = 0; kk < K; kk += STEP) {
    if (kk + sub * VPT + VPT > K) {
      break;
    }
    float xv[VPT];
    const device T* xc = xp + kk + sub * VPT;
    #pragma unroll
    for (int i = 0; i < VPT; i++) { xv[i] = float(xc[i]); }

    #pragma unroll
    for (int r = 0; r < R; r++) {
      const int row = row0 + r;
      const device uint32_t* wr = we + (size_t)row * WROW + kk / 4 + sub * WORDS;
      float acc[NG] = {0};
      #pragma unroll
      for (int wi = 0; wi < WORDS; wi++) {
        // Bytes {0, 2} and {1, 3} of the word as half2.
        const uint q = wr[wi];
        half2 v02 = as_type<half2>(((q & 0x007f007fu) << 7) | ((q & 0x00800080u) << 8));
        half2 v13 = as_type<half2>(((q & 0x7f007f00u) >> 1) | (q & 0x80008000u));
        float2 f02 = float2(v02);
        float2 f13 = float2(v13);
        const int i0 = wi * 4;
        acc[i0 / 32] += xv[i0 + 0] * f02.x + xv[i0 + 1] * f13.x + xv[i0 + 2] * f02.y + xv[i0 + 3] * f13.y;
      }
      #pragma unroll
      for (int gi = 0; gi < NG; gi++) {
        uint32_t sb = se[(size_t)row * GROW + (kk + sub * VPT) / 32 + gi];
        float sv = as_type<float>(sb == 0 ? 0x400000u : sb << 23);
        result[r] += acc[gi] * sv * 256.0f;
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < R; r++) {
    for (int off = LPR / 2; off > 0; off /= 2) {
      result[r] += simd_shuffle_xor(result[r], off);
    }
  }
`

const nvfp4StoreSource = `
  if (sub == 0) {
    #pragma unroll
    for (int r = 0; r < R; r++) {
      out[(size_t)pair * N + row0 + r] = T(result[r]);
    }
  }
`

// nvfp4MixStoreSource ends the down matvec with convStepMixSource for its
// rows: with MIX each threadgroup holds one simdgroup per pair over the same
// BN rows, so the pairs' outputs meet in threadgroup memory and are summed
// and convolved there in convStepMixSource's order.
//
// mixW [P] float32, state [CK-1, N] float32, cw [N, CK] dtype CW, resIn
// [N], denom [1]; out [N] OutT, nextState [CK-1, N] float32.
const nvfp4MixStoreSource = `
  threadgroup float ys[P][BN];
  if (sub == 0) {
    #pragma unroll
    for (int r = 0; r < R; r++) {
      ys[pair][slot * R + r] = result[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint t = thread_position_in_threadgroup.x;
  if (t < uint(BN)) {
    const int c = tile * BN + int(t);
    float xv = 0.0f;
    for (int p = 0; p < P; p++) {
      xv += mixW[p] * ys[p][t];
    }
    float acc = 0.0f;
    for (int j = 0; j < CK; j++) {
      float tap = j == CK - 1 ? xv : state[j * N + c];
      acc += float(cw[c * CK + j]) * tap;
    }
    float res = RES ? float(resIn[c]) : 0.0f;
    out[c] = OutT((acc + xv) * denom[0] + res);
    for (int j = 0; j < CK - 1; j++) {
      nextState[j * N + c] = j == CK - 2 ? xv : state[(j + 1) * N + c];
    }
  }
`

// nvfp4SwigluStoreSource ends the gate_up matvec with the softcapped
// SwiGLU of swigluSource: the checkpoint interleaves gate and up rows, so
// each simdgroup holds whole (gate, up) pairs. out is [P, N/2].
const nvfp4SwigluStoreSource = `
  if (sub == 0) {
    #pragma unroll
    for (int r = 0; r < R; r += 2) {
      float gate = result[r];
      float up = result[r + 1];
      float gc = metal::tanh(gate / gateCap[0]) * gateCap[0];
      float uc = metal::tanh(up / upCap[0]) * upCap[0];
      out[(size_t)pair * (N / 2) + (row0 + r) / 2] = T(gc / (1.0f + metal::exp(-gate)) * uc);
    }
  }
`

// nvfp4Tiling is the kernel's layout: two simdgroups per 64-thread group,
// each lane covering vpt values per step, lpr lanes summing a row and each
// lane group carrying r consecutive rows (two for SwiGLU, which keeps an
// interleaved gate and up row together). Each of the model's shapes splits
// K into whole steps, so no lane idles on the last one; the decode step
// measured 16.7 ms against 17.9 for one row over all 32 lanes.
type nvfp4Tiling struct{ vpt, lpr, r int }

var (
	nvfp4GateUpTiling = nvfp4Tiling{vpt: 16, lpr: 8, r: 2}
	nvfp4DownTiling   = nvfp4Tiling{vpt: 32, lpr: 4, r: 1}
	mxfp8GateUpTiling = nvfp4Tiling{vpt: 16, lpr: 8, r: 2}
	mxfp8DownTiling   = nvfp4Tiling{vpt: 16, lpr: 8, r: 1}
)

// rows is the tiling's rows per threadgroup.
func (t nvfp4Tiling) rows() int { return 2 * 32 / t.lpr * t.r }

var (
	nvfp4KernelsMu sync.Mutex
	nvfp4Kernels   = map[string]*mlx.MetalKernel{}
	// noFusedExpert keeps the fused expert matvec off (INKLING2_NO_NVFP4_KERNEL=1).
	noFusedExpert = os.Getenv("INKLING2_NO_NVFP4_KERNEL") != ""
)

// fusedNvfp4GatherMatVec runs the expert gather matvec through the custom
// kernel when the shapes fit it: NVFP4 experts (4-bit, group 16, fp8
// scales plus a per-expert global scale) or MXFP8 ones (8-bit, group 32,
// E8M0 scales), one token, x with either one row
// shared by every pair or one row per pair, K a multiple of 16 and N a
// multiple of 16. It returns nil when anything does not fit, so the caller
// can fall back to MLX.
//
// x is [xrows, K] in T (bf16 or fp32), idx is [P] uint32; the result is
// [1, P, 1, N] in T, the shape MLX's GatherQuantizedMatMul returns for the
// same inputs.
func (m *Model) fusedNvfp4GatherMatVec(x, w, scales, global, idx tensor.Array, groupSize, bits int, mode string) tensor.Array {
	return m.nvfp4GatherMatVec(x, w, scales, global, idx, groupSize, bits, mode, nil)
}

// fusedNvfp4GatherSwiglu is fusedNvfp4GatherMatVec over the interleaved
// gate_up experts followed by the softcapped SwiGLU, for fp32 x: the result
// is [1, P, 1, N/2], what fusedSwiglu returns for the matvec's output.
func (m *Model) fusedNvfp4GatherSwiglu(x, w, scales, global, idx tensor.Array, groupSize, bits int, mode string, gateCap, upCap float32) tensor.Array {
	if x.Dtype() != tensor.Float32 {
		return nil
	}
	return m.nvfp4GatherMatVec(x, w, scales, global, idx, groupSize, bits, mode, []tensor.Array{m.o.scalar(gateCap), m.o.scalar(upCap)})
}

// nvfp4GatherMatVec runs the NVFP4 kernel, or the MXFP8 one for 8-bit
// experts with group 32 and no global scale, ending in the SwiGLU when caps
// holds the gate and up softcaps.
func (m *Model) nvfp4GatherMatVec(x, w, scales, global, idx tensor.Array, groupSize, bits int, mode string, caps []tensor.Array) tensor.Array {
	out, _ := m.nvfp4GatherMatVecWith(x, w, scales, global, idx, groupSize, bits, mode, caps, nil)
	return out
}

// nvfp4GatherMatVecWith is nvfp4GatherMatVec, or with mix the down matvec
// and its convStepMix in one kernel, returning the conv's output [1, 1, N]
// and next state [1, kernel-1, N].
func (m *Model) nvfp4GatherMatVecWith(x, w, scales, global, idx tensor.Array, groupSize, bits int, mode string, caps []tensor.Array, mix *expertMix) (tensor.Array, tensor.Array) {
	nv := mode == "nvfp4" && bits == 4 && groupSize == 16 && global != nil
	mx := mode == "mxfp8" && bits == 8 && groupSize == 32 && global == nil
	if !nv && !mx {
		return nil, nil
	}
	if x.Dtype() != tensor.BFloat16 && x.Dtype() != tensor.Float32 {
		return nil, nil
	}
	ws, ss, xs, is := w.Shape(), scales.Shape(), x.Shape(), idx.Shape()
	if len(ws) != 3 || len(ss) != 3 || len(xs) != 2 || len(is) != 1 {
		return nil, nil
	}
	K, N, P := ws[2]*32/bits, ws[1], is[0]
	xrows := xs[0]
	if xs[1] != K || ss[1] != N || ss[2] != K/groupSize || P == 0 || N%16 != 0 || K%groupSize != 0 {
		return nil, nil
	}
	// Either one x row for every pair, or one per pair.
	if !(xrows == 1 || xrows == P) || P%xrows != 0 {
		return nil, nil
	}
	if (idx.Dtype() != tensor.UInt32 && idx.Dtype() != tensor.Int32) || (nv && global.Shape()[0] != ws[0]) {
		return nil, nil
	}
	if mix != nil && !m.expertMixFits(mix, x, N, P) {
		return nil, nil
	}
	_, st, err := m.kernelBackend()
	if err != nil {
		return nil, nil
	}

	swiglu := caps != nil
	t := map[[2]bool]nvfp4Tiling{
		{true, false}: nvfp4DownTiling, {true, true}: nvfp4GateUpTiling,
		{false, false}: mxfp8DownTiling, {false, true}: mxfp8GateUpTiling,
	}[[2]bool{nv, swiglu}]
	bn := t.rows()
	threads := 64
	if mix != nil {
		bn, threads = bn/2, 32*P
	}
	if N%bn != 0 || K%t.vpt != 0 {
		return nil, nil
	}
	key := fmt.Sprintf("%s_%d_%d_%d_%d_%v_%v_%v", mode, K, N, P, xrows, x.Dtype(), swiglu, mix != nil)
	nvfp4KernelsMu.Lock()
	defer nvfp4KernelsMu.Unlock()
	k, ok := nvfp4Kernels[key]
	if !ok {
		inputs, src := []string{"w", "scales", "global", "x", "idx"}, nvfp4MatVecSource
		if mx {
			inputs, src = []string{"w", "scales", "x", "idx"}, mxfp8MatVecSource
		}
		outputs := []string{"out"}
		switch {
		case swiglu:
			inputs, src = append(inputs, "gateCap", "upCap"), src+nvfp4SwigluStoreSource
		case mix != nil:
			inputs, outputs = append(inputs, "mixW", "state", "cw", "resIn", "denom"), append(outputs, "nextState")
			src += nvfp4MixStoreSource
		default:
			src += nvfp4StoreSource
		}
		k, err = mlx.NewMetalKernel("gather_matvec_"+key, inputs, outputs, src, true, false)
		if err != nil {
			return nil, nil
		}
		nvfp4Kernels[key] = k
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	outN := N
	if swiglu {
		outN = N / 2
	}
	grid := N / bn * P * 64
	if mix != nil {
		grid = N / bn * threads
		if cfg.AddOutputArg([]int{1, 1, N}, mlx.Dtype(mix.dtype)) != nil || cfg.AddOutputArg([]int{1, mix.kernel - 1, N}, mlx.Float32) != nil {
			return nil, nil
		}
	} else if err := cfg.AddOutputArg([]int{P, outN}, mlx.Dtype(x.Dtype())); err != nil {
		return nil, nil
	}
	if err := cfg.SetGrid(grid, 1, 1); err != nil {
		return nil, nil
	}
	if err := cfg.SetThreadGroup(threads, 1, 1); err != nil {
		return nil, nil
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(x.Dtype())); err != nil {
		return nil, nil
	}
	rowsPerSimd := 32 / t.lpr * t.r
	for _, a := range []struct {
		name string
		v    int
	}{{"BN", bn}, {"ROWS_PER_SIMD", rowsPerSimd}, {"LPR", t.lpr}, {"R", t.r}, {"VPT", t.vpt}, {"K", K}, {"N", N}, {"P", P}, {"ROWS", xrows}} {
		if err := cfg.AddTemplateArgInt(a.name, a.v); err != nil {
			return nil, nil
		}
	}
	if err := cfg.AddTemplateArgBool("MIX", mix != nil); err != nil {
		return nil, nil
	}
	in := []*mlx.Array{w.(*mlx.Array), scales.(*mlx.Array), x.(*mlx.Array), idx.(*mlx.Array)}
	if nv {
		in = []*mlx.Array{w.(*mlx.Array), scales.(*mlx.Array), global.(*mlx.Array), x.(*mlx.Array), idx.(*mlx.Array)}
	}
	for _, c := range caps {
		in = append(in, c.(*mlx.Array))
	}
	if mix != nil {
		res := mix.res
		if res == nil {
			if res, err = m.zeroVec(N); err != nil {
				return nil, nil
			}
		}
		for _, err := range []error{
			cfg.AddTemplateArgInt("CK", mix.kernel),
			cfg.AddTemplateArgBool("RES", mix.res != nil),
			cfg.AddTemplateArgDtype("CW", mlx.Dtype(mix.convWeight.Dtype())),
			cfg.AddTemplateArgDtype("OutT", mlx.Dtype(mix.dtype)),
		} {
			if err != nil {
				return nil, nil
			}
		}
		denom := float32(1.0 / math.Sqrt(float64(mix.kernel+1)))
		in = append(in, mix.mixW.(*mlx.Array), mix.state.(*mlx.Array), mix.convWeight.(*mlx.Array), res.(*mlx.Array), m.o.scalar(denom).(*mlx.Array))
	}
	outs, err := k.Apply(in, cfg, st)
	if err != nil {
		return nil, nil
	}
	if mix != nil {
		return outs[0], outs[1]
	}
	out := tensor.Array(outs[0])
	r, rerr := m.b.Reshape(out, []int{1, P, 1, outN}, m.s)
	out.Free()
	if rerr != nil {
		return nil, nil
	}
	return r, nil
}

// expertMixFits reports whether mix can follow the down matvec of P pairs
// with N outputs from fp32 rows x.
func (m *Model) expertMixFits(mix *expertMix, x tensor.Array, n, p int) bool {
	if x.Dtype() != tensor.Float32 || p > 32 || mix.mixW.Size() != p || mix.mixW.Dtype() != tensor.Float32 || mix.state == nil || mix.kernel < 2 {
		return false
	}
	if st := mix.state.Shape(); len(st) != 3 || st[1] != mix.kernel-1 || st[2] != n || mix.state.Dtype() != tensor.Float32 {
		return false
	}
	if cs := mix.convWeight.Shape(); len(cs) != 3 || cs[0] != n || cs[1] != mix.kernel || cs[2] != 1 {
		return false
	}
	return mix.res == nil || mix.res.Size() == n
}
