//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package qwen35

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	"github.com/sprout-foundry/sinter/tensor"
)

// writeKernelArchive lays out one F32 tensor in a minimal single-file
// safetensors archive.
func writeKernelArchive(t *testing.T, dir, name string, shape []int, data []float32) {
	t.Helper()
	type entry struct {
		Dtype       string `json:"dtype"`
		Shape       []int  `json:"shape"`
		DataOffsets [2]int `json:"data_offsets"`
	}
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
	}
	header, err := json.Marshal(map[string]any{
		"__metadata__": map[string]string{},
		name:           entry{"F32", shape, [2]int{0, len(raw)}},
	})
	if err != nil {
		t.Fatal(err)
	}
	var size [8]byte
	binary.LittleEndian.PutUint64(size[:], uint64(len(header)))
	out := append(size[:], header...)
	out = append(out, raw...)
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

	load := func(shape []int, data []float32) []float32 {
		dir := t.TempDir()
		const name = "vision_tower.patch_embed.proj.weight"
		writeKernelArchive(t, dir, name, shape, data)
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
