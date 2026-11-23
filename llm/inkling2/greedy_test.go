//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestGreedyArgmaxMatchesLogits checks the GPU argmax path against the
// logits path on the same cached sequence. Greedy generation uses the argmax
// path so it never transfers the vocabulary vector to the CPU.
func TestGreedyArgmaxMatchesLogits(t *testing.T) {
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

	cacheA := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cacheA.Free()
	head, err := b.NewArrayFromInt32(seq[:3], []int{1, 3})
	if err != nil {
		t.Fatalf("head: %v", err)
	}
	if _, err := m.ForwardPrefill(head, 3, cacheA); err != nil {
		head.Free()
		t.Fatalf("prefill: %v", err)
	}
	head.Free()
	want, err := m.ForwardDecode(int(seq[3]), 3, cacheA)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}

	cacheB := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cacheB.Free()
	head, err = b.NewArrayFromInt32(seq[:3], []int{1, 3})
	if err != nil {
		t.Fatalf("head: %v", err)
	}
	if _, err := m.ForwardPrefill(head, 3, cacheB); err != nil {
		head.Free()
		t.Fatalf("prefill: %v", err)
	}
	head.Free()
	got, err := m.ForwardDecodeArgmax(int(seq[3]), 3, cacheB)
	if err != nil {
		t.Fatalf("ForwardDecodeArgmax: %v", err)
	}

	if wa := argmax(want); got != wa {
		t.Errorf("argmax = %d, want %d", got, wa)
	}
}
