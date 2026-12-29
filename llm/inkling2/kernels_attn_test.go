//go:build cgo && darwin && arm64

package inkling2

import (
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/tensor"
)

// TestDecodeAttentionMatchesReference checks both decode attention kernels,
// the wide kernel's block sizes and its int8 rows against a float64
// reference, on a global layer's weights with random q, K, V, sinks and
// rel, and buffers padded past the context.
func TestDecodeAttentionMatchesReference(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b, s := testBackend(t)
	defer s.Free()
	m, err := Load(modelDir(t), b, s)
	if err != nil {
		t.Fatal(err)
	}
	defer m.FreeWeights()
	var a *attnWeights
	for _, lw := range m.w.layers {
		if !lw.isLocal {
			a = lw.attn
			break
		}
	}
	var arrays []tensor.Array
	defer func() {
		for _, x := range arrays {
			x.Free()
		}
	}()
	keep := func(x tensor.Array, err error) tensor.Array {
		if err != nil {
			t.Fatal(err)
		}
		arrays = append(arrays, x)
		return x
	}
	floats := func(x tensor.Array) []float32 {
		v, err := keep(b.AsType(x, tensor.Float32, s)).Float32Data()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	array := func(v []float32, shape []int, dt tensor.Dtype) tensor.Array {
		x := keep(b.NewArrayFromFloat32(v, shape))
		if dt != tensor.Float32 {
			x = keep(b.AsType(x, dt, s))
		}
		return x
	}

	hq, hkv, d := m.cfg.NumAttentionHeads, m.cfg.NumKVHeads, m.cfg.HeadDim
	dr, r := a.relScale.Shape()[1], a.relProj.Shape()[1]
	rscale, proj := floats(a.relScale), floats(a.relProj)
	rng := rand.New(rand.NewSource(1))
	normal := func(k int) []float32 {
		v := make([]float32, k)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	const threshold, tau = 1.0, 1.3
	for _, c := range []struct {
		n, capacity, keysPerBlock int
		q8                        bool
	}{
		{1, 64, 0, false}, {37, 64, 0, false}, {700, 1024, 0, false}, {3000, 3000, 0, false},
		{9000, 13096, 0, false}, {40000, 44096, 0, false}, {20000, 24096, 256, false},
		{37, 64, 0, true}, {3000, 3008, 0, true}, {40000, 44096, 0, true}, {20000, 24096, 256, true},
	} {
		saved := attnKeysPerBlock
		attnKeysPerBlock = c.keysPerBlock
		n, capacity := c.n, c.capacity
		qv, sinkv, relv := normal(hq*d), normal(hq), normal(hq*dr)
		k := array(normal(hkv*capacity*d), []int{1, hkv, capacity, d}, tensor.Float16)
		v := array(normal(hkv*capacity*d), []int{1, hkv, capacity, d}, tensor.Float16)
		if c.q8 {
			k = keep(m.packKVQ8(k, capacity, 0))
			v = keep(m.packKVQ8(v, capacity, 0))
		}
		kv, vv := floats(k), floats(v)
		if c.q8 {
			kv = floats(keep(m.dequantizeKVQ8(k, tensor.Float32)))
			vv = floats(keep(m.dequantizeKVQ8(v, tensor.Float32)))
		}
		idxv := make([]int32, capacity)
		band := make([]float32, capacity)
		inRange := make([]float32, capacity)
		for i := range idxv {
			dist := n - 1 - i
			if dist < 0 {
				band[i], dist = -1e9, 0
			}
			if dist < r {
				idxv[i], inRange[i] = int32(dist), 1
			}
		}
		idx := keep(b.NewArrayFromInt32(idxv, []int{capacity}))
		out, err := m.decodeAttention(array(qv, []int{1, hq, 1, d}, tensor.Float32), k, v,
			array(sinkv, []int{hq}, tensor.Float32), array(relv, []int{hq * dr}, tensor.Float32), a.relScale,
			array([]float32{tau}, []int{1}, tensor.Float32), a.relProj, a.relProjRows, idx,
			array(inRange, []int{capacity}, tensor.Float32), array(band, []int{capacity}, tensor.Float32), nil, threshold)
		attnKeysPerBlock = saved
		if err != nil {
			t.Fatal(err)
		}
		got := floats(keep(out, nil))

		worst := 0.0
		scores := make([]float64, n)
		for h := 0; h < hq; h++ {
			kh := h / (hq / hkv)
			w := make([]float64, dr)
			norm := 0.0
			for j := range w {
				w[j] = float64(relv[h*dr+j]) * float64(rscale[h*dr+j])
				norm += w[j] * w[j]
			}
			clip := math.Min(threshold/(math.Sqrt(norm)+1e-6), 1) * tau
			mx := float64(sinkv[h])
			for j := 0; j < n; j++ {
				dot := 0.0
				for i := 0; i < d; i++ {
					dot += float64(qv[h*d+i]) * float64(kv[(kh*capacity+j)*d+i])
				}
				bias := 0.0
				for x := 0; inRange[j] != 0 && x < dr; x++ {
					bias += w[x] * clip * float64(proj[x*r+int(idxv[j])])
				}
				scores[j] = dot/math.Sqrt(float64(d)) + bias
				mx = math.Max(mx, scores[j])
			}
			sum := math.Exp(float64(sinkv[h]) - mx)
			o := make([]float64, d)
			for j := 0; j < n; j++ {
				e := math.Exp(scores[j] - mx)
				sum += e
				for i := range o {
					o[i] += e * float64(vv[(kh*capacity+j)*d+i])
				}
			}
			for i := range o {
				worst = math.Max(worst, math.Abs(o[i]/sum-float64(got[h*d+i])))
			}
		}
		if worst > 1e-4 {
			t.Errorf("%d keys in %d, %d per block, int8 %v: max |diff| %.3g", n, capacity, c.keysPerBlock, c.q8, worst)
		}
	}
}
