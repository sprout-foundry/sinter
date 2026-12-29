//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// The decode step's K/V row write, in place.
//
// slice_update writes into its input's buffer only when nothing else holds
// that buffer at encode time. A pipelined decode encodes step n+1 while step
// n's command buffer, which still references every K/V buffer it attended
// over, is in flight, so each step copied all its K/V buffers (1.4 GB at 16K
// context) to add one row. This kernel stores the row straight into the
// buffer, which MLX sees as an input only, and passes q through: attention
// reads the buffer after the write because it consumes the kernel's q.
//
// The buffer must be an owned, row-contiguous array that the caller keeps
// alive; a broadcast or strided one would be copied by MLX first and the
// write lost.

var kvWriteKernel *mlx.MetalKernel

// kvWriteInPlace selects the in-place row write in the compiled decode step.
var kvWriteInPlace = true

const kvWriteSource = kvQ8RowSource + `
    uint t = thread_position_in_grid.x;
    if (NORM) {
        // One simdgroup per head row: k rows first, then v. K is L2-clipped
        // as l2ClipSource does, V RMS-normalized as rmsNormRowSource does.
        constexpr int PER = (D + 31) / 32;
        if (t < 2 * KH * 32) {
            uint row = t / 32;
            uint lane = t % 32;
            bool isV = row >= KH;
            uint h = isV ? row - KH : row;
            const device float* src = (isV ? vrow : krow) + h * D;
            float v[PER];
            float ss = 0.0f;
            for (int i = 0; i < PER; i++) {
                int d = lane + 32 * i;
                v[i] = d < D ? float(src[d]) : 0.0f;
                ss += v[i] * v[i];
            }
            float tot = simd_sum(ss);
            float f = isV ? metal::rsqrt(tot / D + eps[0]) : min(thresh[0] / (metal::sqrt(tot) + 1e-6f), 1.0f);
            uint base = (h * CAP + uint(at[0])) * D;
            if (Q8) {
                // An int8 row and its scale, where kvPackSource puts them.
                float mx = 0.0f;
                for (int i = 0; i < PER; i++) {
                    mx = max(mx, metal::abs(v[i] * f));
                }
                float qs = simd_max(mx) / 127.0f;
                float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
                device char* head = (device char*)(isV ? vbuf : kbuf) + size_t(h) * CAP * (D + 4);
                int p = at[0];
                for (int i = 0; i < PER; i++) {
                    int d = lane + 32 * i;
                    if (d < D) {
                        head[Q8_CODES(p, D) + d] = char(metal::rint(v[i] * f * inv));
                    }
                }
                if (lane == 0) {
                    *(device float*)(head + Q8_SCALE(p, D)) = qs;
                }
            } else {
                device T* buf = isV ? (device T*)vbuf : (device T*)kbuf;
                for (int i = 0; i < PER; i++) {
                    int d = lane + 32 * i;
                    if (d < D) {
                        buf[base + d] = T(float(v[i] * f));
                    }
                }
            }
        }
    } else if (t < N) {
        uint d = t % D;
        uint h = t / D;
        uint dst = (h * CAP + uint(at[0])) * D + d;
        ((device T*)kbuf)[dst] = T(krow[t]);
        ((device T*)vbuf)[dst] = T(vrow[t]);
    }
    if (t < QN) {
        q_out[t] = q[t];
    }
`

// kvNorm selects writeKVRowInPlace's normalizing form: k L2-clipped to
// thresh and v RMS-normalized with eps before the write.
type kvNorm struct {
	thresh, eps float32
}

// writeKVRowInPlace stores one heads-major k and v row of heads*D values at
// position at of kBuf and vBuf ([1, heads, capacity, D]) and returns q's copy that
// orders the buffers' readers after the write. With norm, k and v are the
// raw fp32 rows and are clipped and normalized on the way in; an int8
// buffer takes only that form, the row quantized as packKVQ8 does.
func (m *Model) writeKVRowInPlace(kBuf, vBuf, k, v, at, q tensor.Array, norm *kvNorm) (tensor.Array, error) {
	bs := kBuf.Shape()
	if len(bs) != 4 || k.Size() != bs[1]*kvBufWidth(kBuf) || v.Size() != k.Size() || vBuf.Dtype() != kBuf.Dtype() {
		return nil, fmt.Errorf("inkling2: in-place kv write needs one row into matching buffers")
	}
	q8 := isKVQ8(kBuf)
	if q8 && norm == nil {
		return nil, fmt.Errorf("inkling2: in-place int8 kv write needs the normalizing form")
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	if norm != nil && (k.Dtype() != tensor.Float32 || v.Dtype() != tensor.Float32) {
		return nil, fmt.Errorf("inkling2: normalizing kv write needs fp32 rows")
	}
	kern, err := m.rowKernel(&kvWriteKernel, "inkling2_kv_write",
		[]string{"kbuf", "vbuf", "krow", "vrow", "at", "q", "thresh", "eps"}, []string{"q_out"}, kvWriteSource)
	if err != nil {
		return nil, err
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	n, qn := k.Size(), q.Size()
	kh := bs[1]
	threads := max(n, qn)
	if norm != nil {
		threads = max(2*kh*32, qn)
	} else {
		norm = &kvNorm{}
	}
	tg := min(threads, 256)
	for threads%tg != 0 {
		tg /= 2
	}
	for _, err := range []error{
		cfg.AddOutputArg(q.Shape(), mlx.Dtype(q.Dtype())),
		cfg.SetGrid(threads, 1, 1),
		cfg.SetThreadGroup(tg, 1, 1),
		cfg.AddTemplateArgDtype("T", mlx.Dtype(kBuf.Dtype())),
		cfg.AddTemplateArgInt("D", kvBufWidth(kBuf)),
		cfg.AddTemplateArgBool("Q8", q8),
		cfg.AddTemplateArgInt("CAP", kvBufPositions(kBuf)),
		cfg.AddTemplateArgInt("N", n),
		cfg.AddTemplateArgInt("QN", qn),
		cfg.AddTemplateArgInt("KH", kh),
		cfg.AddTemplateArgBool("NORM", norm.thresh != 0),
	} {
		if err != nil {
			return nil, err
		}
	}
	outs, err := kern.Apply([]*mlx.Array{kBuf.(*mlx.Array), vBuf.(*mlx.Array), k.(*mlx.Array), v.(*mlx.Array), at.(*mlx.Array), q.(*mlx.Array),
		m.o.scalar(norm.thresh).(*mlx.Array), m.o.scalar(norm.eps).(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, err
	}
	return outs[0], nil
}
