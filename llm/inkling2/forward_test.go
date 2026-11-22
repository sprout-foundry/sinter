//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"
)

// TestForwardSmoke runs a short prompt through the full decoder and checks
// the logits are finite and not degenerate.
func TestForwardSmoke(t *testing.T) {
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

	// "Hello" as a bare token sequence; the tokenizer is not exercised here.
	ids, err := b.NewArrayFromInt32([]int32{9707}, []int{1, 1})
	if err != nil {
		t.Fatalf("ids: %v", err)
	}
	defer ids.Free()

	logits, err := m.ForwardPrefill(ids, 1, nil)
	if err != nil {
		t.Fatalf("ForwardPrefill: %v", err)
	}
	// Logits are truncated to the unpadded vocabulary size.
	want := m.cfg.UnpaddedVocabSize
	if want == 0 {
		want = m.cfg.VocabSize
	}
	if len(logits) != want {
		t.Fatalf("logits len = %d, want %d", len(logits), want)
	}

	// Softcapping bounds every logit to +-30.
	nonFinite := 0
	best, bestIdx := logits[0], 0
	for i, v := range logits {
		if v != v || v > 1e9 || v < -1e9 {
			nonFinite++
		}
		if v > best {
			best, bestIdx = v, i
		}
		if v > 30.001 || v < -30.001 {
			t.Errorf("logit %d = %f exceeds the softcap", i, v)
			break
		}
	}
	if nonFinite > 0 {
		t.Fatalf("%d non-finite logits", nonFinite)
	}
	t.Logf("argmax token %d with logit %f", bestIdx, best)

	// A degenerate model returns the same logit everywhere.
	spread := float32(0)
	for _, v := range logits {
		d := v - logits[0]
		if d < 0 {
			d = -d
		}
		if d > spread {
			spread = d
		}
	}
	if spread < 1e-3 {
		t.Fatalf("logits are flat (spread %g) — the forward pass is not computing", spread)
	}
}
