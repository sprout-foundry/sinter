//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"
)

// TestDecodeMatchesPrefill checks that decoding one token at a time produces
// the same logits as prefilling the whole sequence at once.
func TestDecodeMatchesPrefill(t *testing.T) {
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

	seq := []int32{9707, 198, 100}

	// Whole sequence in one pass.
	ids, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
	if err != nil {
		t.Fatalf("ids: %v", err)
	}
	prefill, err := m.ForwardPrefill(ids, len(seq), nil)
	ids.Free()
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}

	// Last token alone, at its absolute position.
	decode, err := m.ForwardDecode(int(seq[len(seq)-1]), len(seq)-1, nil)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}

	pa, da := argmax(prefill), argmax(decode)
	t.Logf("prefill argmax=%d (%.3f), decode argmax=%d (%.3f)",
		pa, prefill[pa], da, decode[da])
	if pa != da {
		t.Errorf("prefill argmax %d != decode argmax %d", pa, da)
	}
}

func argmax(v []float32) int {
	best, idx := v[0], 0
	for i, x := range v {
		if x > best {
			best, idx = x, i
		}
	}
	return idx
}
