//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"sync"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// qmvSource is MLX's one-row affine 4-bit matvec (qmv and qmv_fast) with
// each lane's arithmetic unchanged, so the result matches QuantizedMatmul
// bit for bit, but with scales and biases read in their stored dtype S
// rather than through fp32 copies, and each block's weights prefetched
// while the previous block is summed.
//
// MLX gives each lane VPT consecutive values of every BLOCK = 32 * VPT
// values; qmv (VPT 8) is used when K is not a multiple of 512, qmv_fast
// (VPT 16) when it is. x is [K] float32, w [N, K/8] uint32, scales and
// biases [N, K/64] in S; y [N] float32.
const qmvSource = `
    constexpr int BLOCK = VPT * 32;
    constexpr int NB = K / BLOCK;
    constexpr int WPT = VPT / 8;
    constexpr int GROUPS = K / 64;
    constexpr int SSTEP = 64 / VPT;

    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row0 = (threadgroup_position_in_grid.x * SG + sg) * RPS;
    if (row0 >= N) {
        return;
    }
    const device uint32_t* wr = w + size_t(row0) * (K / 8) + lane * WPT;
    const device S* sr = scales + size_t(row0) * GROUPS + lane / SSTEP;
    const device S* br = biases + size_t(row0) * GROUPS + lane / SSTEP;

    // Block b + 1's weights load while block b is summed.
    uint32_t wn[RPS][WPT];
    float sn[RPS], bn[RPS];
    #pragma unroll
    for (int r = 0; r < RPS; r++) {
        for (int j = 0; j < WPT; j++) {
            wn[r][j] = wr[r * (K / 8) + j];
        }
        sn[r] = float(sr[r * GROUPS]);
        bn[r] = float(br[r * GROUPS]);
    }
    float result[RPS] = {0};
    for (int b = 0; b < NB; b++) {
        uint32_t wc[RPS][WPT];
        float sc[RPS], bc[RPS];
        #pragma unroll
        for (int r = 0; r < RPS; r++) {
            for (int j = 0; j < WPT; j++) {
                wc[r][j] = wn[r][j];
            }
            sc[r] = sn[r];
            bc[r] = bn[r];
        }
        if (b + 1 < NB) {
            #pragma unroll
            for (int r = 0; r < RPS; r++) {
                for (int j = 0; j < WPT; j++) {
                    wn[r][j] = wr[r * (K / 8) + (b + 1) * (BLOCK / 8) + j];
                }
                sn[r] = float(sr[r * GROUPS + (b + 1) * (BLOCK / 64)]);
                bn[r] = float(br[r * GROUPS + (b + 1) * (BLOCK / 64)]);
            }
        }

        const device float* xp = x + b * BLOCK + lane * VPT;
        float xt[VPT];
        float sum = 0;
        for (int i = 0; i < VPT; i += 4) {
            sum += float(xp[i]) + float(xp[i + 1]) + float(xp[i + 2]) + float(xp[i + 3]);
            xt[i] = xp[i];
            xt[i + 1] = xp[i + 1] / 16.0f;
            xt[i + 2] = xp[i + 2] / 256.0f;
            xt[i + 3] = xp[i + 3] / 4096.0f;
        }
        #pragma unroll
        for (int r = 0; r < RPS; r++) {
            const thread uint16_t* ws = (const thread uint16_t*)wc[r];
            float accum = 0;
            for (int i = 0; i < (VPT / 4); i++) {
                accum +=
                    (xt[4 * i] * (ws[i] & 0x000f) +
                     xt[4 * i + 1] * (ws[i] & 0x00f0) +
                     xt[4 * i + 2] * (ws[i] & 0x0f00) +
                     xt[4 * i + 3] * (ws[i] & 0xf000));
            }
            result[r] += sc[r] * accum + sum * bc[r];
        }
    }
    #pragma unroll
    for (int r = 0; r < RPS; r++) {
        float v = simd_sum(result[r]);
        if (lane == 0) {
            y[row0 + r] = v;
        }
    }
`

var (
	qmvKernelsMu sync.Mutex
	qmvKernels   = map[string]*mlx.MetalKernel{}
)

// qmvRowsPerSimd and qmvSimds are the matvec's rows per simdgroup and
// simdgroups per threadgroup.
var (
	qmvRowsPerSimd = 4
	qmvSimds       = 2
)

// matvec4 is l.Forward for one fp32 row through qmvSource, or nil when the
// projection is not affine 4-bit with group 64, has a bias, or K is not a
// multiple of MLX's qmv block. outShape gives the result's shape.
func (m *Model) matvec4(l *llm.Linear, x tensor.Array, outShape []int) tensor.Array {
	if l == nil || !l.IsQuantized() || l.Bias() != nil {
		return nil
	}
	return m.matvec4Raw(l.QW(), l.QScales(), l.QBiases(), l.QGroupSize(), l.QBits(), l.QMode(), x, outShape)
}

// matvec4Raw is matvec4 over a packed weight w with its scales and biases.
func (m *Model) matvec4Raw(w, sc, bi tensor.Array, groupSize, bits int, mode string, x tensor.Array, outShape []int) tensor.Array {
	if w == nil || bits != 4 || groupSize != 64 || mode != "affine" || bi == nil || x.Dtype() != tensor.Float32 {
		return nil
	}
	ws := w.Shape()
	if len(ws) != 2 {
		return nil
	}
	n, k := ws[0], ws[1]*8
	if x.Size() != k || shapeProd(outShape) != n {
		return nil
	}
	vpt := 8
	if k%512 == 0 {
		vpt = 16
	}
	rows := qmvRowsPerSimd * qmvSimds
	if k%(32*vpt) != 0 || n%rows != 0 {
		return nil
	}
	if sc.Dtype() != bi.Dtype() || (sc.Dtype() != tensor.BFloat16 && sc.Dtype() != tensor.Float32 && sc.Dtype() != tensor.Float16) {
		return nil
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil
	}
	key := fmt.Sprintf("%d_%v_%d_%d", k, sc.Dtype(), qmvRowsPerSimd, qmvSimds)
	qmvKernelsMu.Lock()
	kern, ok := qmvKernels[key]
	if !ok {
		kern, err = mlx.NewMetalKernel("inkling2_qmv_"+key, []string{"x", "w", "scales", "biases"}, []string{"y"}, qmvSource, true, false)
		if err != nil {
			qmvKernelsMu.Unlock()
			return nil
		}
		qmvKernels[key] = kern
	}
	qmvKernelsMu.Unlock()
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg(outShape, mlx.Float32),
		cfg.SetGrid(n/rows*32*qmvSimds, 1, 1),
		cfg.SetThreadGroup(32*qmvSimds, 1, 1),
		cfg.AddTemplateArgInt("K", k),
		cfg.AddTemplateArgInt("N", n),
		cfg.AddTemplateArgInt("VPT", vpt),
		cfg.AddTemplateArgInt("RPS", qmvRowsPerSimd),
		cfg.AddTemplateArgInt("SG", qmvSimds),
		cfg.AddTemplateArgDtype("S", mlx.Dtype(sc.Dtype())),
	} {
		if err != nil {
			return nil
		}
	}
	outs, err := kern.Apply([]*mlx.Array{x.(*mlx.Array), w.(*mlx.Array), sc.(*mlx.Array), bi.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil
	}
	return outs[0]
}

// project is l.Forward, through matvec4 for a single fp32 row.
func (m *Model) project(l *llm.Linear, x tensor.Array) (tensor.Array, error) {
	if useMatvec4 && l.IsQuantized() && x.Dtype() == tensor.Float32 {
		xs := x.Shape()
		if x.Size() == xs[len(xs)-1] {
			out := append(append([]int(nil), xs[:len(xs)-1]...), l.QW().Shape()[0])
			if y := m.matvec4(l, x, out); y != nil {
				return y, nil
			}
		}
	}
	return l.Forward(x, m.b, m.s)
}

// useMatvec4 routes project's single rows through matvec4.
var useMatvec4 = true
