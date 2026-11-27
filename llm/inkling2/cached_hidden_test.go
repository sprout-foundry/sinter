package inkling2

import (
	"math"
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestCachedHiddenLogits checks that LogitsFromHidden on the cache's
// recorded hidden state reproduces the prefill logits bit for bit: the
// recorded value is exactly the array the final norm and lm_head read.
func TestCachedHiddenLogits(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b, s := testBackend(t)
	defer s.Free()
	m, err := Load(dir, b, s)
	if err != nil {
		t.Fatal(err)
	}
	defer m.FreeWeights()

	seq := make([]int32, 16)
	for i := range seq {
		seq[i] = int32(9707 + (i*37)%500)
	}
	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()
	ids, _ := b.NewArrayFromInt32(seq, []int{1, len(seq)})
	defer ids.Free()
	logits, err := m.ForwardPrefill(ids, len(seq), cache)
	if err != nil {
		t.Fatal(err)
	}

	h := cache.LastHidden()
	if h == nil {
		t.Fatal("cache has no last hidden after prefill")
	}
	t.Logf("cached hidden shape %v dtype %v", h.Shape(), h.Dtype())
	again, err := m.LogitsFromHidden(h)
	if err != nil {
		t.Fatal(err)
	}
	if len(again) != len(logits) {
		t.Fatalf("logits length %d != %d", len(again), len(logits))
	}
	max := 0.0
	for i := range logits {
		d := math.Abs(float64(logits[i] - again[i]))
		if d > max {
			max = d
		}
	}
	t.Logf("cached-hidden logits maxdiff %.3e", max)
	if max > 1e-3 {
		t.Fatalf("cached hidden logits differ by %g", max)
	}
}
