//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen35

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// tensorEntry is one tensor in a minimal safetensors archive.
type tensorEntry struct {
	Dtype       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets [2]int `json:"data_offsets"`
}

// writeKernelArchive lays the given tensors, name to F32 data and shape,
// into a minimal single-file safetensors archive.
func writeKernelArchive(t *testing.T, dir string, tensors map[string]struct {
	shape []int
	data  []float32
}) {
	t.Helper()
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	header := map[string]any{"__metadata__": map[string]string{}}
	var body []byte
	for _, name := range names {
		tt := tensors[name]
		raw := make([]byte, len(tt.data)*4)
		for i, v := range tt.data {
			binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
		}
		header[name] = tensorEntry{"F32", tt.shape, [2]int{len(body), len(body) + len(raw)}}
		body = append(body, raw...)
	}
	rawHeader, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var size [8]byte
	binary.LittleEndian.PutUint64(size[:], uint64(len(rawHeader)))
	out := append(size[:], rawHeader...)
	out = append(out, body...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
}

// writeQuantizedKernelArchive writes the kernel as an MLX affine-quantized
// triplet: a U32 [out, packed] weight holding one continuous LSB-first
// bitstream per row, with F32 [out, groups] scales and biases. With scale
// 1 and bias 0 the stored integers are the weights themselves.
func writeQuantizedKernelArchive(t *testing.T, dir, name string, outDim, window, bits, groupSize int, q []uint32) {
	t.Helper()
	packed := (window*bits + 31) / 32
	weight := make([]uint32, outDim*packed)
	for r := 0; r < outDim; r++ {
		bit := 0
		for i := 0; i < window; i++ {
			v := q[r*window+i] & ((1 << uint(bits)) - 1)
			word, off := bit/32, bit%32
			weight[r*packed+word] |= v << uint(off)
			if off+bits > 32 {
				weight[r*packed+word+1] |= v >> uint(32-off)
			}
			bit += bits
		}
	}
	groups := (window + groupSize - 1) / groupSize
	ones := make([]float32, outDim*groups)
	zeros := make([]float32, outDim*groups)
	for i := range ones {
		ones[i] = 1
	}
	weightBytes := make([]byte, len(weight)*4)
	for i, w := range weight {
		binary.LittleEndian.PutUint32(weightBytes[4*i:], w)
	}
	header := map[string]any{"__metadata__": map[string]string{}}
	var body []byte
	put := func(n string, dtype string, shape []int, raw []byte) {
		header[n] = tensorEntry{dtype, shape, [2]int{len(body), len(body) + len(raw)}}
		body = append(body, raw...)
	}
	put(name, "U32", []int{outDim, packed}, weightBytes)
	asF32 := func(v []float32) []byte {
		raw := make([]byte, len(v)*4)
		for i, f := range v {
			binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(f))
		}
		return raw
	}
	put(strings.TrimSuffix(name, ".weight")+".scales", "F32", []int{outDim, groups}, asF32(ones))
	put(strings.TrimSuffix(name, ".weight")+".biases", "F32", []int{outDim, groups}, asF32(zeros))
	rawHeader, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var size [8]byte
	binary.LittleEndian.PutUint64(size[:], uint64(len(rawHeader)))
	out := append(size[:], rawHeader...)
	out = append(out, body...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), out, 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestLoadFlattenedTransposedLayouts loads the same Conv3d kernel stored in
// both axis orders checkpoints use and requires one [window, out] matrix:
// the stock and tuned exports of one model differ in exactly this, and the
// result must not depend on which arrived.
func TestLoadFlattenedTransposedLayouts(t *testing.T) {
	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		t.Skip("no GPU backend available")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	stream, err := backend.DefaultGPUStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Free()

	const outDim, inCh, temporal, patch = 5, 3, 2, 4
	const window = inCh * temporal * patch * patch
	// target is the kernel in [out][c][t][h][w] order — the flattened
	// window the convolution reduces over — with distinct values per
	// element so a wrong axis map cannot cancel out.
	target := make([]float32, outDim*window)
	for i := range target {
		target[i] = float32(i)/8 - 20
	}
	// The same kernel in MLX's [out][t][h][w][c] order.
	mlx := make([]float32, len(target))
	for o := 0; o < outDim; o++ {
		for t := 0; t < temporal; t++ {
			for h := 0; h < patch; h++ {
				for w := 0; w < patch; w++ {
					for c := 0; c < inCh; c++ {
						dst := (((o*temporal+t)*patch+h)*patch + w) * inCh
						src := (((o*inCh+c)*temporal+t)*patch+h)*patch + w
						mlx[dst+c] = target[src]
					}
				}
			}
		}
	}

	const name = "vision_tower.patch_embed.proj.weight"
	load := func(shape []int, data []float32) []float32 {
		dir := t.TempDir()
		writeKernelArchive(t, dir, map[string]struct {
			shape []int
			data  []float32
		}{name: {shape, data}})
		sf, err := llm.OpenSafetensors(filepath.Join(dir, "model.safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		defer sf.Release()
		w, err := loadFlattenedTransposed(sf, name, inCh, temporal, patch, backend, stream, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer w.Free()
		got, err := w.Float32Data()
		if err != nil {
			t.Fatal(err)
		}
		return got
	}

	hf := load([]int{outDim, inCh, temporal, patch, patch}, target)
	gotMLX := load([]int{outDim, temporal, patch, patch, inCh}, mlx)
	if len(hf) != window*outDim || len(gotMLX) != window*outDim {
		t.Fatalf("lengths %d and %d, want %d", len(hf), len(gotMLX), window*outDim)
	}
	// The result is [window, outDim], so element (i, o) sits at i*outDim+o.
	for i := 0; i < window; i++ {
		for o := 0; o < outDim; o++ {
			want := target[o*window+i]
			if hf[i*outDim+o] != want {
				t.Errorf("hf layout: [%d,%d] = %v, want %v", i, o, hf[i*outDim+o], want)
			}
			if gotMLX[i*outDim+o] != want {
				t.Errorf("mlx layout: [%d,%d] = %v, want %v", i, o, gotMLX[i*outDim+o], want)
			}
		}
	}
}

// TestLoadFlattenedTransposedQuantizedKernel covers a kernel stored as an
// affine-quantized triplet, the layout a tuned build produces when it
// quantizes the tower. Affine packing flattens the kernel to [out, packed],
// so the loader must recover the window from the config, not the shape.
func TestLoadFlattenedTransposedQuantizedKernel(t *testing.T) {
	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		t.Skip("no GPU backend available")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	stream, err := backend.DefaultGPUStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Free()

	const outDim, inCh, temporal, patch = 5, 3, 2, 4
	const window = inCh * temporal * patch * patch
	const bits, groupSize = 4, 16
	// Small non-negative integers so they survive 4-bit storage exactly.
	q := make([]uint32, outDim*window)
	for i := range q {
		q[i] = uint32(i%7 + 1)
	}
	want := make([]float32, len(q))
	for i, v := range q {
		want[i] = float32(v)
	}

	dir := t.TempDir()
	const name = "vision_tower.patch_embed.proj.weight"
	writeQuantizedKernelArchive(t, dir, name, outDim, window, bits, groupSize, q)
	sf, err := llm.OpenSafetensors(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer sf.Release()
	quant := &llm.QuantConfig{GroupSize: groupSize, Bits: bits, Mode: "affine"}
	w, err := loadFlattenedTransposed(sf, name, inCh, temporal, patch, backend, stream, quant)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Free()
	got, err := w.Float32Data()
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != outDim*window {
		t.Fatalf("got %d values, want %d", len(got), outDim*window)
	}
	// The result is [window, outDim], so element (i, o) sits at i*outDim+o.
	for i := 0; i < window; i++ {
		for o := 0; o < outDim; o++ {
			if got[i*outDim+o] != want[o*window+i] {
				t.Fatalf("[%d,%d] = %v, want %v", i, o, got[i*outDim+o], want[o*window+i])
			}
		}
	}
}
