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

const kvWriteSource = `
    uint t = thread_position_in_grid.x;
    if (t < N) {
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

// writeKVRowInPlace stores one [1, heads, 1, D] k and v row at position at
// of kBuf and vBuf ([1, heads, capacity, D]) and returns a copy of q that
// orders the buffers' readers after the write.
func (m *Model) writeKVRowInPlace(kBuf, vBuf, k, v, at, q tensor.Array) (tensor.Array, error) {
	bs := kBuf.Shape()
	if len(bs) != 4 || k.Shape()[2] != 1 || vBuf.Dtype() != kBuf.Dtype() {
		return nil, fmt.Errorf("inkling2: in-place kv write needs one row into matching buffers")
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	kern, err := m.rowKernel(&kvWriteKernel, "inkling2_kv_write",
		[]string{"kbuf", "vbuf", "krow", "vrow", "at", "q"}, []string{"q_out"}, kvWriteSource)
	if err != nil {
		return nil, err
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	n, qn := k.Size(), q.Size()
	threads := max(n, qn)
	tg := min(threads, 256)
	for threads%tg != 0 {
		tg /= 2
	}
	for _, err := range []error{
		cfg.AddOutputArg(q.Shape(), mlx.Dtype(q.Dtype())),
		cfg.SetGrid(threads, 1, 1),
		cfg.SetThreadGroup(tg, 1, 1),
		cfg.AddTemplateArgDtype("T", mlx.Dtype(kBuf.Dtype())),
		cfg.AddTemplateArgInt("D", bs[3]),
		cfg.AddTemplateArgInt("CAP", bs[2]),
		cfg.AddTemplateArgInt("N", n),
		cfg.AddTemplateArgInt("QN", qn),
	} {
		if err != nil {
			return nil, err
		}
	}
	outs, err := kern.Apply([]*mlx.Array{kBuf.(*mlx.Array), vBuf.(*mlx.Array), k.(*mlx.Array), v.(*mlx.Array), at.(*mlx.Array), q.(*mlx.Array)}, cfg, s)
	if err != nil {
		return nil, err
	}
	return outs[0], nil
}
