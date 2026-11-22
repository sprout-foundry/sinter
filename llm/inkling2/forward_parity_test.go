//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"
)

// TestForwardMultiToken checks the argmax for several tokens against the
// reference implementation's output.
func TestForwardMultiToken(t *testing.T) {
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

	cases := []struct {
		token int
		want  int
	}{
		{9707, 68014},
		{198, 3269},
		{100, 68014},
	}
	for _, c := range cases {
		ids, err := b.NewArrayFromInt32([]int32{int32(c.token)}, []int{1, 1})
		if err != nil {
			t.Fatalf("ids: %v", err)
		}
		logits, err := m.ForwardPrefill(ids, 1, nil)
		ids.Free()
		if err != nil {
			t.Fatalf("token %d: %v", c.token, err)
		}
		best, bestIdx := logits[0], 0
		for i, v := range logits {
			if v > best {
				best, bestIdx = v, i
			}
		}
		t.Logf("token %d -> argmax %d (logit %.3f)", c.token, bestIdx, best)
		if bestIdx != c.want {
			t.Errorf("token %d: argmax %d, want %d", c.token, bestIdx, c.want)
		}
	}
}
