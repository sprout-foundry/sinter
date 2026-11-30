//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"math"
	"math/rand"
	"testing"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// readQuantizedWeights must agree with MLX's own dequantize for every width
// MLX supports. Widths that don't divide 32 (3, 5, 6) pack values across
// uint32 word boundaries; reading 32/bits values per word silently corrupts
// everything past the first word, which is what a 5-bit LoRA merge did
// before this test existed.
func TestReadQuantizedWeightsMatchesMLX(t *testing.T) {
	if !mlx.Available() {
		t.Skip("MLX backend unavailable")
	}
	backend := tensor.DetectBackend()
	if backend == nil {
		t.Skip("no backend")
	}
	stream, err := backend.DefaultStream()
	if err != nil {
		t.Fatal(err)
	}
	const outDim, inDim = 8, 128 // inDim a multiple of the group size for every width
	rng := rand.New(rand.NewSource(3))
	w := make([]float32, outDim*inDim)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * 0.05
	}
	arr := mustArray(t, backend, w, []int{outDim, inDim})
	defer arr.Free()

	for _, bits := range []int{2, 3, 4, 5, 6, 8} {
		parts, err := backend.Quantize(arr, 64, bits, "affine", stream)
		if err != nil {
			t.Fatalf("bits=%d quantize: %v", bits, err)
		}
		if len(parts) < 3 {
			t.Fatalf("bits=%d: affine quantize returned %d parts, want [w scales biases]", bits, len(parts))
		}
		for _, p := range parts {
			if err := p.Eval(); err != nil {
				t.Fatal(err)
			}
			defer p.Free()
		}
		got, shape, err := readQuantizedWeights(parts[0], parts[1], parts[2], bits, 64)
		if err != nil {
			t.Fatalf("bits=%d readQuantizedWeights: %v", bits, err)
		}
		if shape[0] != outDim || shape[1] != inDim {
			t.Fatalf("bits=%d shape %v, want [%d %d]", bits, shape, outDim, inDim)
		}
		truthArr, err := backend.Dequantize(parts[0], parts[1], parts[2], 64, bits, "affine", stream)
		if err != nil {
			t.Fatalf("bits=%d dequantize: %v", bits, err)
		}
		defer truthArr.Free()
		if err := truthArr.Eval(); err != nil {
			t.Fatal(err)
		}
		tb, err := truthArr.RawBytes()
		if err != nil {
			t.Fatal(err)
		}
		if len(tb) != len(got)*4 {
			t.Fatalf("bits=%d truth has %d bytes, want %d", bits, len(tb), len(got)*4)
		}
		var maxDiff float32
		for i, v := range got {
			tv := math.Float32frombits(uint32(tb[i*4]) | uint32(tb[i*4+1])<<8 | uint32(tb[i*4+2])<<16 | uint32(tb[i*4+3])<<24)
			d := v - tv
			if d < 0 {
				d = -d
			}
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff != 0 {
			t.Errorf("bits=%d: Go dequant differs from MLX (max |Δ| = %g)", bits, maxDiff)
		}
	}
}
