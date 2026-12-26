//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestCachedDecodeMatchesPrefill checks that decoding with a populated KV
// cache produces the same logits as prefilling the whole sequence. This is
// the property that makes incremental generation correct: the cached path
// must see the same keys, values and convolution windows a full pass would.
func TestCachedDecodeMatchesPrefill(t *testing.T) {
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

	seq := []int32{9707, 198, 100, 220}

	// Full prefill of all four tokens.
	ids, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
	if err != nil {
		t.Fatalf("ids: %v", err)
	}
	want, err := m.ForwardPrefill(ids, len(seq), nil)
	ids.Free()
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}

	// Prefill the first three into a cache, then decode the fourth.
	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()

	head, err := b.NewArrayFromInt32(seq[:3], []int{1, 3})
	if err != nil {
		t.Fatalf("head ids: %v", err)
	}
	if _, err := m.ForwardPrefill(head, 3, cache); err != nil {
		head.Free()
		t.Fatalf("cached prefill: %v", err)
	}
	head.Free()

	got, err := m.ForwardDecode(int(seq[3]), 3, cache)
	if err != nil {
		t.Fatalf("cached decode: %v", err)
	}

	wa, ga := argmax(want), argmax(got)
	t.Logf("prefill argmax=%d (%.4f), cached decode argmax=%d (%.4f)",
		wa, want[wa], ga, got[ga])
	if wa != ga {
		t.Errorf("argmax %d != %d", ga, wa)
	}

	// The logits should agree closely, not just at the argmax. The paths
	// round differently (prefill attention reads half inputs, decode reads
	// fp32 and bf16), and each is up to ~0.85 off the fp32 op-by-op
	// prefill on this prompt, so the bound leaves room for that.
	var maxDiff float32
	for i := range want {
		d := want[i] - got[i]
		if d < 0 {
			d = -d
		}
		if d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("max logit difference %.4f", maxDiff)
	if maxDiff > 1.0 {
		t.Errorf("cached decode diverges from prefill: max diff %.4f", maxDiff)
	}
}
