//go:build cgo && darwin && arm64

package inkling2

import (
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/tensor"
)

// TestConvPrefillMatchesOps checks the prefill conv kernel against the op
// form, with and without a carried state and a residual, for chunks longer
// and shorter than the kernel's window.
func TestConvPrefillMatchesOps(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b, s := testBackend(t)
	defer s.Free()
	m := &Model{b: b, s: s, cfg: &Config{}}
	m.o = ops{b: b, s: s, m: m}
	defer m.o.freeScalars()

	const c, kernel = 48, 4
	rng := rand.New(rand.NewSource(11))
	arr := func(shape ...int) tensor.Array {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		a, err := b.NewArrayFromFloat32(v, shape)
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	values := func(a tensor.Array) []float32 {
		f, _ := b.AsType(a, tensor.Float32, s)
		defer f.Free()
		d, err := f.Float32Data()
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	maxDiff := func(a, b []float32) float64 {
		if len(a) != len(b) {
			t.Fatalf("lengths %d and %d", len(a), len(b))
		}
		var md float64
		for i := range a {
			md = math.Max(md, math.Abs(float64(a[i]-b[i])))
		}
		return md
	}
	weight := arr(c, kernel, 1)
	defer weight.Free()
	for _, rows := range []int{2, 3, 37} {
		for _, withState := range []bool{false, true} {
			x := arr(1, rows, c)
			res := arr(1, rows, c)
			var state tensor.Array
			if withState {
				state = arr(1, kernel-1, c)
			}
			want, wantNext, err := m.shortConvOps(x, weight, state, rows)
			if err != nil {
				t.Fatal(err)
			}
			got, gotNext, err := m.convPrefill(x, weight, state, nil, tensor.Float32)
			if err != nil {
				t.Fatal(err)
			}
			if d := maxDiff(values(got), values(want)); d > 1e-5 {
				t.Errorf("rows %d state %v: out max |diff| %.3g", rows, withState, d)
			}
			if d := maxDiff(values(gotNext), values(wantNext)); d > 0 {
				t.Errorf("rows %d state %v: next state max |diff| %.3g", rows, withState, d)
			}
			sum, _ := b.Add(want, res, s)
			added, addedNext, err := m.convPrefill(x, weight, state, res, tensor.Float32)
			if err != nil {
				t.Fatal(err)
			}
			if d := maxDiff(values(added), values(sum)); d > 1e-5 {
				t.Errorf("rows %d state %v: residual out max |diff| %.3g", rows, withState, d)
			}
			for _, a := range []tensor.Array{x, res, state, want, wantNext, got, gotNext, sum, added, addedNext} {
				freeArr(a)
			}
		}
	}
}
