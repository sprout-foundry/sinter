//go:build cgo && darwin && arm64

package inkling2

import (
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/tensor"
)

// TestRowKernelsKeepSquareHeadsLayout runs the RMS and L2-clip row kernels
// on a [1, heads, L, D] input with L == heads and no outShape: the shape
// matches the heads-major pattern, but nothing asked for a transpose, so
// every row must stay in place.
func TestRowKernelsKeepSquareHeadsLayout(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b, s := testBackend(t)
	defer s.Free()
	m := &Model{b: b, s: s, cfg: &Config{}}
	m.o = ops{b: b, s: s, m: m}
	defer m.o.freeScalars()

	const heads, l, d = 8, 8, 128
	const eps, threshold = 1e-6, 4.0
	rng := rand.New(rand.NewSource(3))
	data := make([]float32, heads*l*d)
	for i := range data {
		data[i] = float32(rng.NormFloat64()) * float32(1+i/d%3)
	}
	x, err := b.NewArrayFromFloat32(data, []int{1, heads, l, d})
	if err != nil {
		t.Fatal(err)
	}
	defer x.Free()

	wantRMS := make([]float32, len(data))
	wantClip := make([]float32, len(data))
	for r := 0; r < heads*l; r++ {
		row := data[r*d : (r+1)*d]
		var ss float64
		for _, v := range row {
			ss += float64(v) * float64(v)
		}
		inv := 1 / math.Sqrt(ss/d+eps)
		clip := math.Min(1, threshold/math.Sqrt(ss))
		for i, v := range row {
			wantRMS[r*d+i] = float32(float64(v) * inv)
			wantClip[r*d+i] = float32(float64(v) * clip)
		}
	}

	check := func(name string, got tensor.Array, want []float32) {
		t.Helper()
		defer got.Free()
		g, err := got.Float32Data()
		if err != nil {
			t.Fatal(err)
		}
		var md float64
		for i := range want {
			md = math.Max(md, math.Abs(float64(g[i]-want[i])))
		}
		if md > 1e-4 {
			t.Errorf("%s: max |diff| %.4g", name, md)
		}
	}
	rms, err := m.fusedRMSRows(x, eps, tensor.Float32, nil)
	if err != nil {
		t.Fatal(err)
	}
	check("rms rows", rms, wantRMS)
	clipped, err := m.fusedL2Clip(x, nil, threshold, 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	check("l2 clip", clipped, wantClip)
}
