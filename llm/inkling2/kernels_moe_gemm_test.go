//go:build cgo && darwin && arm64

package inkling2

import (
	"math"
	"math/rand"
	"runtime"
	"sort"
	"testing"

	"github.com/sprout-foundry/sinter/tensor"
)

// TestSortedExpertMatMulMatchesGatherQMM checks the grouped expert GEMM and
// its epilogues against gather_qmm on one layer per quant mode, with skewed
// routing: empty experts, segments shorter and longer than a tile, and a
// partial last tile. The weighted epilogue scatters its rows in reverse.
func TestSortedExpertMatMulMatchesGatherQMM(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b, s := testBackend(t)
	defer s.Free()
	m, err := Load(modelDir(t), b, s)
	if err != nil {
		t.Fatal(err)
	}
	defer m.FreeWeights()

	const n = 1000
	numExperts := m.cfg.NRoutedExperts
	rng := rand.New(rand.NewSource(5))
	experts := make([]int32, n)
	for i := range experts {
		u := rng.Float64()
		experts[i] = int32(float64(numExperts) * u * u * u)
	}
	sort.Slice(experts, func(i, j int) bool { return experts[i] < experts[j] })
	ea, _ := b.NewArrayFromInt32(experts, []int{n})
	defer ea.Free()
	idx, _ := b.AsType(ea, tensor.UInt32, s)
	defer idx.Free()
	rowW := make([]float32, n)
	for i := range rowW {
		rowW[i] = rng.Float32()
	}
	weights, _ := b.NewArrayFromFloat32(rowW, []int{n})
	defer weights.Free()
	rev := make([]int32, n)
	for i := range rev {
		rev[i] = int32(n - 1 - i)
	}
	reversed, _ := b.NewArrayFromInt32(rev, []int{n})
	defer reversed.Free()

	tiles, maxTiles, err := m.sortedExpertTiles(idx, numExperts)
	if err != nil {
		t.Fatal(err)
	}
	defer tiles.Free()

	halfArr := func(rows, cols int) tensor.Array {
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = float32(rng.NormFloat64()) * 0.5
		}
		a, _ := b.NewArrayFromFloat32(v, []int{rows, cols})
		h, _ := b.AsType(a, tensor.Float16, s)
		a.Free()
		return h
	}
	maxDiff := func(got, want tensor.Array) float64 {
		g, _ := b.AsType(got, tensor.Float32, s)
		defer g.Free()
		w, _ := b.AsType(want, tensor.Float32, s)
		defer w.Free()
		gd, err := g.Float32Data()
		if err != nil {
			t.Fatal(err)
		}
		wd, _ := w.Float32Data()
		if len(gd) != len(wd) {
			t.Fatalf("got %d values, want %d", len(gd), len(wd))
		}
		var md float64
		for i := range wd {
			md = math.Max(md, math.Abs(float64(gd[i]-wd[i])))
		}
		return md
	}
	gatherRef := func(x tensor.Array, e *expertWeight) tensor.Array {
		xs := x.Shape()
		x3, _ := b.Reshape(x, []int{xs[0], 1, xs[1]}, s)
		defer x3.Free()
		out, err := b.GatherQuantizedMatMul(x3, e.packed, e.scales, nil, e.globalSc, nil, idx, true, e.groupSize, e.bits, e.mode, true, s)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Free()
		flat, _ := b.Reshape(out, []int{xs[0], e.packed.Shape()[1]}, s)
		return flat
	}

	seen := map[string]bool{}
	for _, lw := range m.w.layers {
		if lw.mlp == nil || seen[lw.mlp.gateUp.mode] || !sortedGemmFits(lw.mlp.gateUp) || !sortedGemmFits(lw.mlp.down) {
			continue
		}
		mode := lw.mlp.gateUp.mode
		seen[mode] = true
		func() {
			x := halfArr(n, m.cfg.HiddenSize)
			defer x.Free()
			ref := gatherRef(x, lw.mlp.gateUp)
			defer ref.Free()
			got, err := m.sortedExpertMatMul(x, nil, n, lw.mlp.gateUp, tiles, maxTiles, sortedGemmPlain, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Free()
			if d := maxDiff(got, ref); d > 0.01 {
				t.Errorf("%s gate_up: max |diff| %.4g", mode, d)
			}

			// The same product with x's rows read through a row map.
			const tokens = 300
			srcRows := make([]int32, n)
			for i := range srcRows {
				srcRows[i] = int32(rng.Intn(tokens))
			}
			rowSrc, _ := b.NewArrayFromInt32(srcRows, []int{n})
			defer rowSrc.Free()
			xu := halfArr(tokens, m.cfg.HiddenSize)
			defer xu.Free()
			xg, err := m.takeRows(xu, rowSrc, n, m.cfg.HiddenSize)
			if err != nil {
				t.Fatal(err)
			}
			defer xg.Free()
			refG := gatherRef(xg, lw.mlp.gateUp)
			defer refG.Free()
			gotG, err := m.sortedExpertMatMul(xu, rowSrc, n, lw.mlp.gateUp, tiles, maxTiles, sortedGemmPlain, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer gotG.Free()
			if d := maxDiff(gotG, refG); d > 0.01 {
				t.Errorf("%s gathered gate_up: max |diff| %.4g", mode, d)
			}

			refAct, err := m.fusedSwiglu(ref, float32(m.cfg.MLPGateSoftcap), float32(m.cfg.MLPUpSoftcap))
			if err != nil {
				t.Fatal(err)
			}
			defer refAct.Free()
			act, err := m.sortedExpertMatMul(x, nil, n, lw.mlp.gateUp, tiles, maxTiles, sortedGemmSwiglu, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer act.Free()
			if d := maxDiff(act, refAct); d > 0.01 {
				t.Errorf("%s swiglu: max |diff| %.4g", mode, d)
			}

			down := gatherRef(act, lw.mlp.down)
			defer down.Free()
			w2, _ := b.Reshape(weights, []int{n, 1}, s)
			defer w2.Free()
			scaled, _ := b.Multiply(down, w2, s)
			defer scaled.Free()
			// Row r goes to row n-1-r.
			refW, err := m.takeRows(scaled, reversed, n, scaled.Shape()[1])
			if err != nil {
				t.Fatal(err)
			}
			defer refW.Free()
			gotW, err := m.sortedExpertMatMul(act, nil, n, lw.mlp.down, tiles, maxTiles, sortedGemmWeighted, weights, reversed)
			if err != nil {
				t.Fatal(err)
			}
			defer gotW.Free()
			if d := maxDiff(gotW, refW); d > 0.01 {
				t.Errorf("%s weighted down: max |diff| %.4g", mode, d)
			}
		}()
	}
	if len(seen) == 0 {
		t.Skip("no expert layer fits the grouped GEMM")
	}
}
