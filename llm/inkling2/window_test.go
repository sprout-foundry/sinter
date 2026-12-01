//go:build cgo && darwin && arm64

package inkling2

import (
	"fmt"
	"math"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

func TestLongContextWindow(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	b, s := testBackend(t)
	defer s.Free()

	m, err := Load(dir, b, s)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.FreeWeights()

	n := 2*m.cfg.SlidingWindow + 51
	seq := make([]int32, n)
	for i := range seq {
		seq[i] = int32(9707 + (i*37)%500)
	}

	all, err := b.NewArrayFromInt32(seq, []int{1, n})
	if err != nil {
		t.Fatalf("ids: %v", err)
	}
	want, err := m.ForwardPrefill(all, n, nil)
	all.Free()
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}

	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()
	head, err := b.NewArrayFromInt32(seq[:n-1], []int{1, n - 1})
	if err != nil {
		t.Fatalf("head: %v", err)
	}
	if _, err := m.ForwardPrefill(head, n-1, cache); err != nil {
		head.Free()
		t.Fatalf("cached prefill: %v", err)
	}
	head.Free()
	t.Logf("cached len after prefill = %d", cache.CachedLen())

	got, err := m.ForwardDecode(int(seq[n-1]), n-1, cache)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	checkSameDistribution(t, "long-context", want, got)

	// A mid-sequence position, so the failing case is not only the final
	// token of a prompt that overshoots the window by a few positions.
	mid := 2*m.cfg.SlidingWindow - 48
	all2, err := b.NewArrayFromInt32(seq[:mid+1], []int{1, mid + 1})
	if err != nil {
		t.Fatalf("ids2: %v", err)
	}
	want2, err := m.ForwardPrefill(all2, mid+1, nil)
	all2.Free()
	if err != nil {
		t.Fatalf("prefill2: %v", err)
	}
	cache2 := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache2.Free()
	h2, err := b.NewArrayFromInt32(seq[:mid], []int{1, mid})
	if err != nil {
		t.Fatalf("h2: %v", err)
	}
	if _, err := m.ForwardPrefill(h2, mid, cache2); err != nil {
		h2.Free()
		t.Fatalf("cached prefill2: %v", err)
	}
	h2.Free()
	got2, err := m.ForwardDecode(int(seq[mid]), mid, cache2)
	if err != nil {
		t.Fatalf("decode2: %v", err)
	}
	checkSameDistribution(t, fmt.Sprintf("mid=%d", mid), want2, got2)
}

// checkSameDistribution requires two next-token logit vectors to predict the
// same distribution. Prefill and decode run different kernels (batched
// versus per-token expert matmuls), and over thousands of positions and 48
// layer visits that rounding shifts some MoE routing, which moves tail
// logits by up to ~2 while the distribution barely changes (measured KL
// below 3e-3, top-1 probability within 0.013: eager prefill 0.004, the
// bf16 fused kernel 0.013). So the check is on the distribution, not the
// max logit.
func checkSameDistribution(t *testing.T, label string, want, got []float32) {
	t.Helper()
	p, q := softmax64(want), softmax64(got)
	var kl, maxDiff float64
	for i := range p {
		if p[i] > 1e-12 {
			kl += p[i] * math.Log(p[i]/math.Max(q[i], 1e-30))
		}
		maxDiff = math.Max(maxDiff, math.Abs(float64(want[i]-got[i])))
	}
	top := argmax(want)
	t.Logf("%s: argmax %d/%d KL=%.2e top-1 prob %.4f/%.4f max logit diff %.4f",
		label, top, argmax(got), kl, p[top], q[top], maxDiff)
	if argmax(got) != top {
		t.Errorf("%s: argmax %d, want %d", label, argmax(got), top)
	}
	if kl > 1e-2 || math.Abs(p[top]-q[top]) > 2e-2 {
		t.Errorf("%s: distributions diverge (KL %.3g)", label, kl)
	}
}

func softmax64(x []float32) []float64 {
	mx := x[0]
	for _, v := range x {
		mx = max(mx, v)
	}
	out := make([]float64, len(x))
	var z float64
	for i, v := range x {
		out[i] = math.Exp(float64(v - mx))
		z += out[i]
	}
	for i := range out {
		out[i] /= z
	}
	return out
}
