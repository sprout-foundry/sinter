//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"math"
	"os"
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

        int x0 = b * BLOCK + lane * VPT;
        float xv[VPT];
        for (int i = 0; i < VPT; i++) {
            xv[i] = QMV_X(x0 + i);
        }
        float xt[VPT];
        float sum = 0;
        for (int i = 0; i < VPT; i += 4) {
            sum += xv[i] + xv[i + 1] + xv[i + 2] + xv[i + 3];
            xt[i] = xv[i];
            xt[i + 1] = xv[i + 1] / 16.0f;
            xt[i + 2] = xv[i + 2] / 256.0f;
            xt[i + 3] = xv[i + 3] / 4096.0f;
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
            QMV_STORE(row0 + r, v);
        }
    }
`

// The x load and the stores of qmvSource: the conv store is convStepSource
// for one row, so it matches the separate conv kernel bit for bit.
const (
	qmvLoadPlain  = "#define QMV_X(j) (x[j])\n"
	qmvStorePlain = "#define QMV_STORE(row, v) y[row] = v\n"
	// The conv store: state [K-1, N], cw [N, K] dtype CW, resIn [N] dtype
	// RT, denom [1]; y [N], nextState [K-1, N].
	qmvStoreConv = `#define QMV_STORE(row, v) do { \
        float cx_ = v; \
        float ca_ = 0.0f; \
        for (int j = 0; j < CK; j++) { \
            float tap = j < CK - 1 ? state[j * N + (row)] : cx_; \
            ca_ += float(cw[(row) * CK + j]) * tap; \
        } \
        float cr_ = RES ? float(resIn[row]) : 0.0f; \
        y[row] = (ca_ + cx_) * denom[0] + cr_; \
        for (int j = 0; j < CK - 1; j++) { \
            nextState[j * N + (row)] = j == CK - 2 ? cx_ : state[(j + 1) * N + (row)]; \
        } \
    } while (0)
`
)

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
	y, _ := m.matvec4Fused(w, sc, bi, groupSize, bits, mode, x, outShape, nil)
	return y
}

// matvecFusion runs the output through convStepSource for one row: state
// [1, K-1, N], convWeight [N, K, 1], convRes [1, 1, N] or nil; the shifted
// state is returned too.
type matvecFusion struct {
	convState, convWeight, convRes tensor.Array
}

// matvec4Fused is matvec4Raw with f's conv on the output, returning nil
// when anything does not fit.
func (m *Model) matvec4Fused(w, sc, bi tensor.Array, groupSize, bits int, mode string, x tensor.Array, outShape []int, f *matvecFusion) (y, nextState tensor.Array) {
	if w == nil || bits != 4 || groupSize != 64 || mode != "affine" || bi == nil || x.Dtype() != tensor.Float32 {
		return nil, nil
	}
	ws := w.Shape()
	if len(ws) != 2 {
		return nil, nil
	}
	n, k := ws[0], ws[1]*8
	if x.Size() != k || shapeProd(outShape) != n {
		return nil, nil
	}
	vpt := 8
	if k%512 == 0 {
		vpt = 16
	}
	rows := qmvRowsPerSimd * qmvSimds
	if k%(32*vpt) != 0 || n%rows != 0 {
		return nil, nil
	}
	if sc.Dtype() != bi.Dtype() || (sc.Dtype() != tensor.BFloat16 && sc.Dtype() != tensor.Float32 && sc.Dtype() != tensor.Float16) {
		return nil, nil
	}
	conv := f != nil && f.convWeight != nil
	ck := 0
	if conv {
		cs, ss := f.convWeight.Shape(), f.convState.Shape()
		if len(cs) != 3 || cs[0] != n || cs[2] != 1 || f.convState.Dtype() != tensor.Float32 || len(ss) != 3 || ss[1] != cs[1]-1 || ss[2] != n ||
			(f.convRes != nil && f.convRes.Size() != n) {
			return nil, nil
		}
		ck = cs[1]
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, nil
	}
	key := fmt.Sprintf("%d_%v_%d_%d_%v", k, sc.Dtype(), qmvRowsPerSimd, qmvSimds, conv)
	qmvKernelsMu.Lock()
	kern, ok := qmvKernels[key]
	if !ok {
		inputs, outputs := []string{"x", "w", "scales", "biases"}, []string{"y"}
		src := qmvLoadPlain
		if conv {
			inputs, outputs = append(inputs, "state", "cw", "resIn", "denom"), append(outputs, "nextState")
			src += qmvStoreConv
		} else {
			src += qmvStorePlain
		}
		kern, err = mlx.NewMetalKernel("inkling2_qmv_"+key, inputs, outputs, src+qmvSource, true, false)
		if err != nil {
			qmvKernelsMu.Unlock()
			return nil, nil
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
			return nil, nil
		}
	}
	in := []*mlx.Array{x.(*mlx.Array), w.(*mlx.Array), sc.(*mlx.Array), bi.(*mlx.Array)}
	if conv {
		res := f.convRes
		if res == nil {
			if res, err = m.zeroVec(n); err != nil {
				return nil, nil
			}
		}
		denom := float32(1.0 / math.Sqrt(float64(ck+1)))
		for _, err := range []error{
			cfg.AddOutputArg([]int{1, ck - 1, n}, mlx.Float32),
			cfg.AddTemplateArgInt("CK", ck),
			cfg.AddTemplateArgBool("RES", f.convRes != nil),
			cfg.AddTemplateArgDtype("CW", mlx.Dtype(f.convWeight.Dtype())),
			cfg.AddTemplateArgDtype("RT", mlx.Dtype(res.Dtype())),
		} {
			if err != nil {
				return nil, nil
			}
		}
		in = append(in, f.convState.(*mlx.Array), f.convWeight.(*mlx.Array), res.(*mlx.Array), m.o.scalar(denom).(*mlx.Array))
	}
	outs, err := kern.Apply(in, cfg, s)
	if err != nil {
		return nil, nil
	}
	if conv {
		return outs[0], outs[1]
	}
	return outs[0], nil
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
	if y, err := m.projectDense(l, x); y != nil || err != nil {
		return y, err
	}
	return l.Forward(x, m.b, m.s)
}

// projectDenseRows is the row count from which a quantized projection
// dequantizes its weight to fp16 and runs a dense matmul: at a 2048-row
// prefill chunk MLX's dense fp16 kernels outrun its quantized ones by a
// third, and below a few hundred rows the dequantization does not pay.
const projectDenseRows = 512

var noDenseProject = os.Getenv("INKLING2_NO_DENSE_PROJECT") != ""

// projectDense is l.Forward for a many-row x through an fp16 copy of the
// weight made for this call, or nil when l does not qualify. The result
// keeps x's dtype.
func (m *Model) projectDense(l *llm.Linear, x tensor.Array) (tensor.Array, error) {
	xs := x.Shape()
	in := xs[len(xs)-1]
	if noDenseProject || !l.IsQuantized() || l.Bias() != nil || l.QMode() != "affine" || x.Size()/in < projectDenseRows {
		return nil, nil
	}
	var owned []tensor.Array
	defer func() {
		for _, a := range owned {
			freeArr(a)
		}
	}()
	half := func(a tensor.Array) (tensor.Array, error) {
		if a.Dtype() == tensor.Float16 {
			return a, nil
		}
		h, err := m.b.AsType(a, tensor.Float16, m.s)
		if err == nil {
			owned = append(owned, h)
		}
		return h, err
	}
	xh, err := half(x)
	if err != nil {
		return nil, err
	}
	sc, err := half(l.QScales())
	if err != nil {
		return nil, err
	}
	bi, err := half(l.QBiases())
	if err != nil {
		return nil, err
	}
	w, err := m.b.Dequantize(l.QW(), sc, bi, l.QGroupSize(), l.QBits(), l.QMode(), m.s)
	if err != nil {
		return nil, err
	}
	owned = append(owned, w)
	wt, err := m.b.Transpose(w, m.s)
	if err != nil {
		return nil, err
	}
	owned = append(owned, wt)
	out, err := m.b.MatMul(xh, wt, m.s)
	if err != nil || x.Dtype() == tensor.Float16 {
		return out, err
	}
	owned = append(owned, out)
	return m.b.AsType(out, x.Dtype(), m.s)
}

// vocabLogits is the vocabulary head over h, through matvec4 for one fp32
// row.
func (m *Model) vocabLogits(h tensor.Array) (tensor.Array, error) {
	if w, sc, bi, gs, bits, mode := m.logitsW.Quantized(); useMatvec4 && w != nil && h.Dtype() == tensor.Float32 && h.Size() == h.Shape()[len(h.Shape())-1] {
		out := append(append([]int(nil), h.Shape()[:len(h.Shape())-1]...), w.Shape()[0])
		if logits := m.matvec4Raw(w, sc, bi, gs, bits, mode, h, out); logits != nil {
			return logits, nil
		}
	}
	return m.logitsW.Logits(h, m.b, m.s)
}

// useMatvec4 routes project's single rows through matvec4.
var useMatvec4 = true
