//go:build darwin && arm64 && cgo

package inkling2

import (
	"fmt"
	"os"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// Int8 K/V for the compiled step's full-attention slots.
//
// Their buffers grow with the context, and at long context reading them is
// most of the decode attention's time. A row of D values is stored as D
// int8 codes with an fp32 scale, max |x| / 127. Positions go in groups of
// kvQ8Group: a group's rows of codes, then its scales, so each row of codes
// keeps the 128-byte alignment that rows of codes and scales interleaved
// lost (the attention read them 25% slower). A buffer is
// [1, heads, capacity / kvQ8Group, kvQ8Group * (D + 4)] int8, one array
// like any other K/V buffer through the step's inputs and grows. K is
// L2-clipped and V RMS-normalized, so a row's values sit within a narrow
// range of its largest.

// compiledKVQ8 stores the full-attention slots in int8 once they hold
// attnWideKeys positions. Shorter buffers stay on the first attention
// kernel, which reads fp16 only: int8 from the start decoded 0.7% slower at
// a 400-token prompt.
var compiledKVQ8 = os.Getenv("INKLING2_KV_Q8") != "0"

// kvQ8For reports whether a slot of capacity positions is stored in int8.
func kvQ8For(local bool, capacity int) bool {
	return compiledKVQ8 && !local && capacity >= attnWideKeys
}

const kvQ8Group = 32

func isKVQ8(buf tensor.Array) bool { return buf.Dtype() == tensor.Int8 }

// kvBufPositions is the positions a K/V buffer holds.
func kvBufPositions(buf tensor.Array) int {
	if isKVQ8(buf) {
		return buf.Shape()[2] * kvQ8Group
	}
	return buf.Shape()[2]
}

// kvBufWidth is the values per position a K/V buffer holds.
func kvBufWidth(buf tensor.Array) int {
	if isKVQ8(buf) {
		return buf.Shape()[3]/kvQ8Group - 4
	}
	return buf.Shape()[3]
}

// kvBufLen is a buffer's length along its position axis for n positions.
func kvBufLen(buf tensor.Array, n int) int {
	if isKVQ8(buf) {
		return n / kvQ8Group
	}
	return n
}

// kvQ8RowSource defines the byte offsets of position p's codes and scale in
// a head of a grouped int8 buffer.
const kvQ8RowSource = `
    #define Q8_CODES(p, D) (size_t((p) / 32) * (32 * ((D) + 4)) + size_t((p) % 32) * (D))
    #define Q8_SCALE(p, D) (size_t((p) / 32) * (32 * ((D) + 4)) + size_t(32 * (D)) + size_t((p) % 32) * 4)
`

var (
	kvPackKernel    *mlx.MetalKernel
	kvDequantKernel *mlx.MetalKernel
)

// kvPackSource: one simdgroup per (head, position) of the buffer, PER
// values a lane. Positions [span[1], span[1] + span[0]) take x's rows, the
// rest zeros.
// The in-place row write rounds the same way.
const kvPackSource = kvQ8RowSource + `
    constexpr int PER = D / 32;
    uint r = thread_position_in_grid.x / 32;
    uint lane = thread_position_in_grid.x % 32;
    uint h = r / CAP;
    int p = int(r % CAP);
    int L = span[0];
    int j = p - span[1];
    float v[PER];
    float mx = 0.0f;
    for (int i = 0; i < PER; i++) {
        v[i] = j >= 0 && j < L ? float(x[(size_t(h) * L + j) * D + lane * PER + i]) : 0.0f;
        mx = max(mx, metal::abs(v[i]));
    }
    float s = simd_max(mx) / 127.0f;
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    device char* head = (device char*)out + size_t(h) * CAP * (D + 4);
    for (int i = 0; i < PER; i++) {
        head[Q8_CODES(p, D) + lane * PER + i] = char(metal::rint(v[i] * inv));
    }
    if (lane == 0) {
        *(device float*)(head + Q8_SCALE(p, D)) = s;
    }
`

const kvDequantSource = kvQ8RowSource + `
    constexpr int PER = D / 32;
    uint r = thread_position_in_grid.x / 32;
    uint lane = thread_position_in_grid.x % 32;
    uint h = r / CAP;
    int p = int(r % CAP);
    const device char* head = (const device char*)x + size_t(h) * CAP * (D + 4);
    float s = *(const device float*)(head + Q8_SCALE(p, D));
    for (int i = 0; i < PER; i++) {
        out[size_t(r) * D + lane * PER + i] = T(float(head[Q8_CODES(p, D) + lane * PER + i]) * s);
    }
`

// packKVQ8 builds a grouped int8 buffer of capacity positions from src
// [1, heads, L, D], whose rows go to positions [at, at + L).
func (m *Model) packKVQ8(src tensor.Array, capacity, at int) (tensor.Array, error) {
	sh := src.Shape()
	heads, l, d := sh[1], sh[2], sh[3]
	if capacity%kvQ8Group != 0 || at+l > capacity {
		return nil, fmt.Errorf("inkling2: int8 kv pack of %d rows at %d into %d positions", l, at, capacity)
	}
	out := []int{1, heads, capacity / kvQ8Group, kvQ8Group * (d + 4)}
	span, err := m.b.NewArrayFromInt32([]int32{int32(l), int32(at)}, []int{2})
	if err != nil {
		return nil, err
	}
	defer span.Free()
	return m.kvQ8Kernel(&kvPackKernel, "inkling2_kv_pack", kvPackSource, []tensor.Array{src, span}, heads, capacity, d, out, tensor.Int8)
}

// dequantizeKVQ8 unpacks a grouped int8 buffer into [1, heads, positions,
// D] of dtype dt.
func (m *Model) dequantizeKVQ8(buf tensor.Array, dt tensor.Dtype) (tensor.Array, error) {
	heads, capacity, d := buf.Shape()[1], kvBufPositions(buf), kvBufWidth(buf)
	return m.kvQ8Kernel(&kvDequantKernel, "inkling2_kv_dequant", kvDequantSource, []tensor.Array{buf}, heads, capacity, d, []int{1, heads, capacity, d}, dt)
}

func (m *Model) kvQ8Kernel(slot **mlx.MetalKernel, name, src string, in []tensor.Array, heads, capacity, d int, outShape []int, dt tensor.Dtype) (tensor.Array, error) {
	if d%32 != 0 {
		return nil, fmt.Errorf("inkling2: %s needs rows of a multiple of 32, got %d", name, d)
	}
	_, s, err := m.kernelBackend()
	if err != nil {
		return nil, err
	}
	names := []string{"x", "span"}[:len(in)]
	kern, err := m.rowKernel(slot, name, names, []string{"out"}, src)
	if err != nil {
		return nil, err
	}
	cfg := mlx.NewMetalKernelConfig()
	defer cfg.Free()
	for _, err := range []error{
		cfg.AddOutputArg(outShape, mlx.Dtype(dt)),
		cfg.SetGrid(heads*capacity*32, 1, 1),
		cfg.SetThreadGroup(256, 1, 1),
		cfg.AddTemplateArgInt("D", d),
		cfg.AddTemplateArgInt("CAP", capacity),
		cfg.AddTemplateArgDtype("T", mlx.Dtype(dt)),
	} {
		if err != nil {
			return nil, err
		}
	}
	args := make([]*mlx.Array, len(in))
	for i, a := range in {
		args[i] = a.(*mlx.Array)
	}
	outs, err := kern.Apply(args, cfg, s)
	if err != nil {
		return nil, fmt.Errorf("inkling2: %s: %w", name, err)
	}
	return outs[0], nil
}
