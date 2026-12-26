//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"os"
	"sync"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// Grouped expert GEMM for prefill: the pairs are sorted by expert, so each
// expert's rows are one contiguous segment of x. A tile is up to BM rows of
// one segment; sortedExpertTiles lists them on the GPU, and each threadgroup
// multiplies one tile by BN output columns of its expert's dequantized
// weights. MLX's gather_qmm_rhs runs 16x32 tiles of two simdgroups and
// recomputes a tile for every expert it straddles; this one runs 32x128
// tiles of four, each simdgroup owning 32 rows by 32 columns.

const (
	sortedGemmRows    = 32
	sortedGemmCols    = 128
	sortedGemmDepth   = 32
	sortedGemmThreads = 128
)

// noSortedGemm sends the sorted experts back to gather_qmm.
var noSortedGemm = os.Getenv("INKLING2_NO_SORTED_GEMM") != ""

// The epilogues: raw output, the SwiGLU of the interleaved gate/up columns,
// or the output scaled by each row's router weight.
const (
	sortedGemmPlain = iota
	sortedGemmSwiglu
	sortedGemmWeighted
)

// sortedTilesSource fills tiles [MAXT, 3] with (expert, first row, end row)
// per tile, unused entries with expert -1. experts is [P] sorted.
const sortedTilesSource = `
    threadgroup int first[E + 1];
    threadgroup int offset[E + 1];
    const int tid = thread_position_in_threadgroup.x;
    for (int e = tid; e <= E; e += TG) {
        int lo = 0, hi = P;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (int(experts[mid]) < e) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        first[e] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int total = 0;
        for (int e = 0; e < E; ++e) {
            offset[e] = total;
            total += (first[e + 1] - first[e] + BM - 1) / BM;
        }
        offset[E] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < E; e += TG) {
        const int end = first[e + 1];
        int t = offset[e];
        for (int r = first[e]; r < end; r += BM, ++t) {
            tiles[3 * t] = e;
            tiles[3 * t + 1] = r;
            tiles[3 * t + 2] = min(r + BM, end);
        }
    }
    for (int t = offset[E] + tid; t < MAXT; t += TG) {
        tiles[3 * t] = -1;
        tiles[3 * t + 1] = 0;
        tiles[3 * t + 2] = 0;
    }
`

// sortedGemmSource computes out[r] = x[r] . dequant(W[e])^T for the rows
// of each tile. NV selects NVFP4 weights (w [E, N, K/8] uint32 of E2M1
// nibbles, scales [E, N, K/16] E4M3, global [E]), otherwise MXFP8 (w
// [E, N, K/4] uint32 of E4M3 bytes, scales [E, N, K/32] E8M0). The weight
// decodes are the ones in the gather matvec kernels.
const sortedGemmSource = `
    constexpr int LDX = BK + 8;
    constexpr int LDW = BN + 8;
    constexpr int WROW = NV ? K / 8 : K / 4;
    constexpr int GROW = NV ? K / 16 : K / 32;
    constexpr float INV_ENC = 1.0f / (448.0f * 6.0f);
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int t = threadgroup_position_in_grid.y;
    const int e = tiles[3 * t];
    if (e < 0) {
        return;
    }
    const int r0 = tiles[3 * t + 1];
    const int r1 = tiles[3 * t + 2];
    const int n0 = threadgroup_position_in_grid.x * BN;

    threadgroup half Xs[BM * LDX];
    threadgroup half Ws[BK * LDW];

    simdgroup_float8x8 acc[BM / 8][4];
    #pragma unroll
    for (int i = 0; i < BM / 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Each thread dequantizes one weight row per K step.
    const device uint32_t* wrow = w + ((size_t)e * N + n0 + tid) * WROW;
    const device uint8_t* srow = scales + ((size_t)e * N + n0 + tid) * GROW;
    const float gscale = NV ? float(global[e]) * INV_ENC * 16384.0f : 256.0f;

    // The next step's x rows and weight words are loaded into registers
    // before this step's products, so their latency hides behind the MMAs.
    constexpr int XIT = BM * BK / 8 / TG;
    constexpr int WWORDS = NV ? BK / 8 : BK / 4;
    // With GATHER, sorted row r reads x row rowSrc[r].
    const device T* xrow[XIT];
    int xcol[XIT];
    #pragma unroll
    for (int it = 0; it < XIT; ++it) {
        const int c = int(tid) + it * TG;
        const int row = r0 + c / (BK / 8);
        xcol[it] = (c % (BK / 8)) * 8;
        xrow[it] = row < r1 ? x + (size_t)(GATHER ? rowSrc[row] : row) * K : nullptr;
    }
    vec<T, 4> xr[XIT][2];
    uint wq[WWORDS];
    uint sbits;
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int it = 0; it < XIT; ++it) {
            xr[it][0] = vec<T, 4>(0);
            xr[it][1] = vec<T, 4>(0);
            if (xrow[it] != nullptr) {
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(xrow[it] + k0 + xcol[it]);
                xr[it][0] = xp[0];
                xr[it][1] = xp[1];
            }
        }
        #pragma unroll
        for (int i = 0; i < WWORDS / 4; ++i) {
            const uint4 q4 = *(const device uint4*)(wrow + k0 / (NV ? 8 : 4) + i * 4);
            wq[i * 4 + 0] = q4.x;
            wq[i * 4 + 1] = q4.y;
            wq[i * 4 + 2] = q4.z;
            wq[i * 4 + 3] = q4.w;
        }
        sbits = 0;
        #pragma unroll
        for (int i = 0; i < (NV ? BK / 16 : BK / 32); ++i) {
            sbits |= uint(srow[k0 / (NV ? 16 : 32) + i]) << (8 * i);
        }
    };
    fetch(0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int it = 0; it < XIT; ++it) {
            const int c = int(tid) + it * TG;
            const int r = c / (BK / 8);
            const int col = (c % (BK / 8)) * 8;
            *(threadgroup half4*)(Xs + r * LDX + col) = half4(xr[it][0]);
            *(threadgroup half4*)(Xs + r * LDX + col + 4) = half4(xr[it][1]);
        }
        // Weight row tid, stored k-major so the B fragments load untransposed.
        threadgroup half* wd = Ws + tid;
        if (NV) {
            #pragma unroll
            for (int wi = 0; wi < WWORDS; ++wi) {
                const uint q = wq[wi];
                const uint sb = (sbits >> (8 * (wi / 2))) & 0xFFu;
                const uint sign = (sb & 0x80u) << 24;
                const uint E8 = (sb >> 3) & 0xFu;
                const uint M = sb & 0x07u;
                float sv = E8 == 0 ? as_type<float>(sign | (118u << 23)) * float(M)
                                   : as_type<float>(sign | ((E8 + 120u) << 23) | (M << 20));
                sv *= gscale;
                const float2 f0 = float2(as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12))) * sv;
                const float2 f1 = float2(as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8))) * sv;
                const float2 f2 = float2(as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4))) * sv;
                const float2 f3 = float2(as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u))) * sv;
                const int kb = wi * 8;
                wd[(kb + 0) * LDW] = half(f0.x);
                wd[(kb + 1) * LDW] = half(f1.x);
                wd[(kb + 2) * LDW] = half(f2.x);
                wd[(kb + 3) * LDW] = half(f3.x);
                wd[(kb + 4) * LDW] = half(f0.y);
                wd[(kb + 5) * LDW] = half(f1.y);
                wd[(kb + 6) * LDW] = half(f2.y);
                wd[(kb + 7) * LDW] = half(f3.y);
            }
        } else {
            #pragma unroll
            for (int wi = 0; wi < WWORDS; ++wi) {
                const uint sb = (sbits >> (8 * (wi / 8))) & 0xFFu;
                const float sv = as_type<float>(sb == 0 ? 0x400000u : sb << 23) * gscale;
                const uint q = wq[wi];
                const float2 f02 = float2(as_type<half2>(((q & 0x007f007fu) << 7) | ((q & 0x00800080u) << 8))) * sv;
                const float2 f13 = float2(as_type<half2>(((q & 0x7f007f00u) >> 1) | (q & 0x80008000u))) * sv;
                const int kb = wi * 4;
                wd[(kb + 0) * LDW] = half(f02.x);
                wd[(kb + 1) * LDW] = half(f13.x);
                wd[(kb + 2) * LDW] = half(f02.y);
                wd[(kb + 3) * LDW] = half(f13.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < K) {
            fetch(k0 + BK);
        }

        #pragma unroll
        for (int kk = 0; kk < BK / 8; ++kk) {
            simdgroup_half8x8 a[BM / 8];
            simdgroup_half8x8 b[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (int i = 0; i < BM / 8; ++i) {
                simdgroup_load(a[i], Xs + i * 8 * LDX + kk * 8, LDX);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(b[j], Ws + kk * 8 * LDW + int(sg) * 32 + j * 8, LDW);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (int i = 0; i < BM / 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int js = (i % 2) ? 3 - j : j;
                    simdgroup_multiply_accumulate(acc[i][js], a[i], b[js], acc[i][js]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The lane holds row fm and columns fn, fn+1 of each 8x8 fragment.
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    #pragma unroll
    for (int i = 0; i < BM / 8; ++i) {
        const int row = r0 + i * 8 + fm;
        if (row >= r1) {
            continue;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + int(sg) * 32 + j * 8 + fn;
            const float v0 = acc[i][j].thread_elements()[0];
            const float v1 = acc[i][j].thread_elements()[1];
            if (EPI == 0) {
                out[(size_t)row * N + col] = OutT(v0);
                out[(size_t)row * N + col + 1] = OutT(v1);
            } else if (EPI == 1) {
                const float gc = metal::tanh(v0 / gateCap[0]) * gateCap[0];
                const float uc = metal::tanh(v1 / upCap[0]) * upCap[0];
                out[(size_t)row * (N / 2) + col / 2] = OutT(gc / (1.0f + metal::exp(-v0)) * uc);
            } else {
                const float rw = float(rowWeight[row]);
                const size_t dst = SCATTER ? size_t(rowDest[row]) : size_t(row);
                out[dst * N + col] = OutT(v0 * rw);
                out[dst * N + col + 1] = OutT(v1 * rw);
            }
        }
    }
`

var (
	sortedGemmMu      sync.Mutex
	sortedTilesKernel *mlx.MetalKernel
	sortedGemmKernels = map[string]*mlx.MetalKernel{}
)

// sortedGemmFits reports whether the grouped GEMM covers e's layout.
func sortedGemmFits(e *expertWeight) bool {
	if noSortedGemm {
		return false
	}
	nv := e.mode == "nvfp4" && e.bits == 4 && e.groupSize == 16 && e.globalSc != nil
	mx := e.mode == "mxfp8" && e.bits == 8 && e.groupSize == 32 && e.globalSc == nil
	if !nv && !mx {
		return false
	}
	ws := e.packed.Shape()
	K, N := ws[2]*32/e.bits, ws[1]
	return K%sortedGemmDepth == 0 && N%sortedGemmCols == 0
}

// sortedExpertTiles lists the BM-row tiles of each expert's segment of the
// sorted experts [P]. It returns the [maxTiles, 3] table and maxTiles, the
// bound the GEMM grid is sized for.
func (m *Model) sortedExpertTiles(experts tensor.Array, numExperts int) (tensor.Array, int, error) {
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, 0, err
	}
	p := experts.Shape()[0]
	maxTiles := (p+sortedGemmRows-1)/sortedGemmRows + numExperts
	sortedGemmMu.Lock()
	if sortedTilesKernel == nil {
		k, kerr := mlx.NewMetalKernel("inkling2_sorted_tiles", []string{"experts"}, []string{"tiles"}, sortedTilesSource, true, false)
		if kerr != nil {
			sortedGemmMu.Unlock()
			return nil, 0, kerr
		}
		sortedTilesKernel = k
	}
	kern := sortedTilesKernel
	sortedGemmMu.Unlock()

	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg([]int{maxTiles, 3}, mlx.Int32); err != nil {
		return nil, 0, err
	}
	const tg = 256
	if err := cfg.SetGrid(tg, 1, 1); err != nil {
		return nil, 0, err
	}
	if err := cfg.SetThreadGroup(tg, 1, 1); err != nil {
		return nil, 0, err
	}
	for _, a := range []struct {
		name string
		v    int
	}{{"E", numExperts}, {"P", p}, {"BM", sortedGemmRows}, {"MAXT", maxTiles}, {"TG", tg}} {
		if err := cfg.AddTemplateArgInt(a.name, a.v); err != nil {
			return nil, 0, err
		}
	}
	outs, err := kern.Apply([]*mlx.Array{experts.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, 0, fmt.Errorf("inkling2: sorted tiles: %w", err)
	}
	return outs[0], maxTiles, nil
}

// sortedExpertMatMul multiplies the sorted rows x [P, K] by their experts'
// weights over the tiles from sortedExpertTiles. With rowSrc [P] given, x
// holds the unsorted rows and sorted row r is x[rowSrc[r]]. epi picks the epilogue:
// sortedGemmPlain returns [P, N] in x's dtype, sortedGemmSwiglu [P, N/2]
// in x's dtype, sortedGemmWeighted [P, N] fp32 scaled by rowWeight [P],
// with row r written to row rowDest[r] when rowDest is given.
func (m *Model) sortedExpertMatMul(x, rowSrc tensor.Array, p int, e *expertWeight, tiles tensor.Array, maxTiles, epi int, rowWeight, rowDest tensor.Array) (tensor.Array, error) {
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	if !sortedGemmFits(e) {
		return nil, fmt.Errorf("inkling2: sorted expert gemm: unsupported %s/%d/%d", e.mode, e.bits, e.groupSize)
	}
	nv := e.mode == "nvfp4"
	ws := e.packed.Shape()
	K, N := ws[2]*32/e.bits, ws[1]
	xs := x.Shape()
	if len(xs) != 2 || xs[1] != K || (rowSrc == nil && xs[0] < p) {
		return nil, fmt.Errorf("inkling2: sorted expert gemm: x %v for K %d", xs, K)
	}
	if x.Dtype() != tensor.Float16 && x.Dtype() != tensor.Float32 {
		return nil, fmt.Errorf("inkling2: sorted expert gemm: x dtype %v", x.Dtype())
	}

	key := fmt.Sprintf("%v_%d", nv, epi)
	sortedGemmMu.Lock()
	kern, ok := sortedGemmKernels[key]
	if !ok {
		// Every variant takes every input, so each branch of the source
		// compiles; the unused ones are scalars.
		inputs := []string{"x", "w", "scales", "tiles", "global", "gateCap", "upCap", "rowWeight", "rowDest", "rowSrc"}
		k, kerr := mlx.NewMetalKernel("inkling2_sorted_gemm_"+key, inputs, []string{"out"}, sortedGemmSource, true, false)
		if kerr != nil {
			sortedGemmMu.Unlock()
			return nil, kerr
		}
		sortedGemmKernels[key] = k
		kern = k
	}
	sortedGemmMu.Unlock()

	outN, outDt := N, x.Dtype()
	switch epi {
	case sortedGemmSwiglu:
		outN = N / 2
	case sortedGemmWeighted:
		outDt = tensor.Float32
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	if err := cfg.AddOutputArg([]int{p, outN}, mlx.Dtype(outDt)); err != nil {
		return nil, err
	}
	if err := cfg.SetGrid(N/sortedGemmCols*sortedGemmThreads, maxTiles, 1); err != nil {
		return nil, err
	}
	if err := cfg.SetThreadGroup(sortedGemmThreads, 1, 1); err != nil {
		return nil, err
	}
	for _, a := range []struct {
		name string
		v    int
	}{{"K", K}, {"N", N}, {"BM", sortedGemmRows}, {"BN", sortedGemmCols}, {"BK", sortedGemmDepth}, {"TG", sortedGemmThreads}, {"EPI", epi}} {
		if err := cfg.AddTemplateArgInt(a.name, a.v); err != nil {
			return nil, err
		}
	}
	if err := cfg.AddTemplateArgBool("NV", nv); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("T", mlx.Dtype(x.Dtype())); err != nil {
		return nil, err
	}
	if err := cfg.AddTemplateArgDtype("OutT", mlx.Dtype(outDt)); err != nil {
		return nil, err
	}
	global, gateCap, upCap := m.o.scalar(1), m.o.scalar(1), m.o.scalar(1)
	if nv {
		global = e.globalSc
	}
	if epi == sortedGemmSwiglu {
		gateCap, upCap = m.o.scalar(float32(m.cfg.MLPGateSoftcap)), m.o.scalar(float32(m.cfg.MLPUpSoftcap))
	}
	if epi == sortedGemmWeighted {
		if rowWeight == nil || rowWeight.Shape()[0] != p {
			return nil, fmt.Errorf("inkling2: sorted expert gemm: row weights for %d rows", p)
		}
	} else {
		rowWeight = m.o.scalar(1)
	}
	scatter := epi == sortedGemmWeighted && rowDest != nil
	if !scatter {
		rowDest = m.o.scalar(0)
	} else if rowDest.Shape()[0] != p {
		return nil, fmt.Errorf("inkling2: sorted expert gemm: row destinations for %d rows", p)
	}
	if err := cfg.AddTemplateArgBool("SCATTER", scatter); err != nil {
		return nil, err
	}
	gather := rowSrc != nil
	if !gather {
		rowSrc = m.o.scalar(0)
	} else if rowSrc.Shape()[0] != p {
		return nil, fmt.Errorf("inkling2: sorted expert gemm: row sources for %d rows", p)
	}
	if err := cfg.AddTemplateArgBool("GATHER", gather); err != nil {
		return nil, err
	}
	in := []*mlx.Array{x.(*mlx.Array), e.packed.(*mlx.Array), e.scales.(*mlx.Array), tiles.(*mlx.Array),
		global.(*mlx.Array), gateCap.(*mlx.Array), upCap.(*mlx.Array), rowWeight.(*mlx.Array), rowDest.(*mlx.Array), rowSrc.(*mlx.Array)}
	outs, err := kern.Apply(in, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: sorted expert gemm: %w", err)
	}
	return outs[0], nil
}
