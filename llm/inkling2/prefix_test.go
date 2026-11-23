//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestDeltaPrefillMatchesFull checks the prefix-cache path: prefill a prefix,
// extend it with a delta through ForwardPrefillFrom, and compare against one
// full pass over the concatenation.
func TestDeltaPrefillMatchesFull(t *testing.T) {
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

	seq := []int32{9707, 198, 100, 220, 44781}
	split := 2

	// Full pass over the whole sequence.
	all, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
	if err != nil {
		t.Fatalf("ids: %v", err)
	}
	want, err := m.ForwardPrefill(all, len(seq), nil)
	all.Free()
	if err != nil {
		t.Fatalf("full prefill: %v", err)
	}

	// Prefix into a cache, then the delta on top of it.
	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()

	head, err := b.NewArrayFromInt32(seq[:split], []int{1, split})
	if err != nil {
		t.Fatalf("head ids: %v", err)
	}
	if _, err := m.ForwardPrefill(head, split, cache); err != nil {
		head.Free()
		t.Fatalf("prefix prefill: %v", err)
	}
	head.Free()

	tail, err := b.NewArrayFromInt32(seq[split:], []int{1, len(seq) - split})
	if err != nil {
		t.Fatalf("tail ids: %v", err)
	}
	got, err := m.ForwardPrefillFrom(tail, len(seq)-split, split, cache)
	tail.Free()
	if err != nil {
		t.Fatalf("delta prefill: %v", err)
	}

	wa, ga := argmax(want), argmax(got)
	t.Logf("full argmax=%d, delta argmax=%d", wa, ga)
	if wa != ga {
		t.Errorf("argmax %d != %d", ga, wa)
	}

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
	if maxDiff > 0.5 {
		t.Errorf("delta prefill diverges: max diff %.4f", maxDiff)
	}
}
