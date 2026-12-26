//go:build cgo && darwin && arm64

package inkling2

import (
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/mlx"
	"github.com/sprout-foundry/sinter/tensor"
)

// TestFusedRelativeAttentionMatchesCPU checks the fused prefill attention
// against a float64 CPU reference of its contract: scores are Q·K scaled,
// plus the bank entry at the query-to-key distance when it is below the
// bank's extent, masked to keys at or after keyStart within the window and
// no later than the query, and the softmax is seeded with a sink logit that
// stands for a zero-value key.
func TestFusedRelativeAttentionMatchesCPU(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b, s := testBackend(t)
	defer s.Free()
	m := &Model{b: b, s: s, cfg: &Config{}}
	m.o = ops{b: b, s: s, m: m}
	defer m.o.freeScalars()
	const hq, hkv, d, r = 24, 8, 128, 64
	gqa := hq / hkv
	rng := rand.New(rand.NewSource(7))
	randF32 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64())
		}
		return out
	}
	// leading is the number of invalid slots at the front of the K/V buffer;
	// the queries are the last l valid positions. Only distances matter, so
	// the reference works in buffer index space.
	for _, tc := range []struct {
		name           string
		l, sk, leading int
		window         int
	}{
		{name: "local: full window hit", l: 40, sk: 40, leading: 0, window: 32},
		{name: "local: delta prefill", l: 24, sk: 70, leading: 0, window: 32},
		{name: "local: leading garbage", l: 24, sk: 70, leading: 9, window: 32},
		{name: "full attention", l: 33, sk: 33, leading: 0, window: 0},
		{name: "full attention: delta", l: 17, sk: 60, leading: 0, window: 0},
		{name: "full attention: leading garbage", l: 17, sk: 60, leading: 7, window: 0},
		{name: "one query, long keys", l: 1, sk: 50, leading: 0, window: 0},
		{name: "full attention: keys beyond the bias", l: 40, sk: 200, leading: 5, window: 0},
		{name: "local: window beyond the bias", l: 40, sk: 200, leading: 0, window: 96},
	} {
		// Not t.Run: every case must run on this pinned goroutine, since
		// the stream's command encoder is thread-local.
		func() {
			l, sk, leading := tc.l, tc.sk, tc.leading
			firstQ := sk - l
			q := randF32(hq * l * d)
			k := randF32(hkv * sk * d)
			v := randF32(hkv * sk * d)
			bank := randF32(hq * l * r)
			sinks := randF32(hq * l)
			scale := float32(1 / math.Sqrt(float64(d)))

			arr := func(vals []float32, shape []int, dt tensor.Dtype) tensor.Array {
				a, err := b.NewArrayFromFloat32(vals, shape)
				if err != nil {
					t.Fatal(err)
				}
				if dt != tensor.Float32 {
					c, err := b.AsType(a, dt, s)
					a.Free()
					if err != nil {
						t.Fatal(err)
					}
					a = c
				}
				return a
			}
			qa := arr(q, []int{1, hq, l, d}, tensor.BFloat16)
			defer qa.Free()
			ka := arr(k, []int{1, hkv, sk, d}, tensor.BFloat16)
			defer ka.Free()
			va := arr(v, []int{1, hkv, sk, d}, tensor.BFloat16)
			defer va.Free()
			// Read the bf16-rounded values back so the reference uses the
			// same inputs the kernel sees.
			round := func(a tensor.Array, n int) []float32 {
				f32, err := b.AsType(a, tensor.Float32, s)
				if err != nil {
					t.Fatal(err)
				}
				defer f32.Free()
				if err := f32.Eval(); err != nil {
					t.Fatalf("eval: %v", err)
				}
				f, err := f32.(*mlx.Array).Float32Data()
				if err != nil || len(f) != n {
					t.Fatalf("readback: %v (n=%d)", err, len(f))
				}
				return f
			}
			qr, kr, vr := round(qa, hq*l*d), round(ka, hkv*sk*d), round(va, hkv*sk*d)

			ba := arr(bank, []int{1, hq, l, r}, tensor.BFloat16)
			defer ba.Free()
			br := round(ba, hq*l*r)
			sa := arr(sinks, []int{1, hq, l, 1}, tensor.Float32)
			defer sa.Free()
			sr := round(sa, hq*l)

			// The kernel takes the bank as [B, L, Hq, R].
			bt, err := b.TransposeAxes(ba, []int{0, 2, 1, 3}, s)
			if err != nil {
				t.Fatal(err)
			}
			defer bt.Free()
			out, err := m.fusedRelativeAttention(qa, ka, va, bt, sa, tc.leading, tc.window)
			if err != nil {
				t.Fatalf("fusedRelativeAttention: %v", err)
			}
			defer out.Free()
			outF, err := b.AsType(out, tensor.Float32, s)
			if err != nil {
				t.Fatal(err)
			}
			defer outF.Free()
			if err := outF.Eval(); err != nil {
				t.Fatalf("eval: %v", err)
			}
			got, err := outF.(*mlx.Array).Float32Data()
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != l*hq*d {
				t.Fatalf("output has %d elements, want %d", len(got), l*hq*d)
			}

			// Reference in float64.
			var maxErr, sumErr float64
			n := 0
			for li := 0; li < l; li++ {
				qpos := firstQ + li
				for h := 0; h < hq; h++ {
					kh := h / gqa
					acc := make([]float64, d)
					// The sink competes for the max like any other logit and
					// stands for a key whose value is zero.
					mx := float64(sr[h*l+li])
					sum := 0.0
					type kv struct {
						p   float64
						key int
					}
					var probs []kv
					for kj := 0; kj < sk; kj++ {
						dist := qpos - kj
						if dist < 0 || kj < leading || (tc.window > 0 && dist >= tc.window) {
							continue
						}
						var dot float64
						for i := 0; i < d; i++ {
							dot += float64(qr[(h*l+li)*d+i]) * float64(kr[(kh*sk+kj)*d+i])
						}
						sc := dot * float64(scale)
						if dist < r {
							sc += float64(br[(h*l+li)*r+dist])
						}
						probs = append(probs, kv{sc, kj})
						if sc > mx {
							mx = sc
						}
					}
					sum = math.Exp(float64(sr[h*l+li]) - mx)
					for _, p := range probs {
						pw := math.Exp(p.p - mx)
						sum += pw
						for i := 0; i < d; i++ {
							acc[i] += pw * float64(vr[(kh*sk+p.key)*d+i])
						}
					}
					for i := 0; i < d; i++ {
						want := acc[i] / sum
						g := float64(got[(li*hq+h)*d+i])
						e := math.Abs(g - want)
						if e > maxErr {
							maxErr = e
						}
						sumErr += e
						n++
					}
				}
			}
			mean := sumErr / float64(n)
			t.Logf("max abs err %.4f, mean %.5f over %d", maxErr, mean, n)
			if maxErr > 0.02 || mean > 0.004 {
				t.Errorf("%s: fused attention off: max abs err %.4f, mean %.5f", tc.name, maxErr, mean)
			}
		}()
	}
}
