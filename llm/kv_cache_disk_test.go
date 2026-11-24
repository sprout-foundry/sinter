//go:build darwin && arm64 && cgo

package llm

import (
	"os"
	"path/filepath"
	"testing"

	_ "github.com/sprout-foundry/sinter/mlx" // registers a real tensor.Backend for this test
	"github.com/sprout-foundry/sinter/tensor"
)

// TestKVCacheDiskRoundTrip guards the actual bytes-on-disk mechanism behind
// spillIdleSlots/ensureSlotResident: a cache built from real backend arrays
// must come back byte-for-byte identical after SaveToDisk + LoadKVCacheFromDisk,
// covering both a full-attention layer (K/V) and a DeltaNet layer (State/
// ConvState) plus an uninitialized layer in between.
func TestKVCacheDiskRoundTrip(t *testing.T) {
	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		t.Skip("no tensor backend available on this platform")
	}
	stream, err := backend.DefaultGPUStream()
	if err != nil {
		t.Fatalf("get stream: %v", err)
	}

	c := NewKVCache(3, stream, backend)
	defer c.Free()

	k, err := backend.NewArrayFromFloat32([]float32{1, 2, 3, 4, 5, 6}, []int{1, 1, 3, 2})
	if err != nil {
		t.Fatalf("new K array: %v", err)
	}
	v, err := backend.NewArrayFromFloat32([]float32{7, 8, 9, 10, 11, 12}, []int{1, 1, 3, 2})
	if err != nil {
		t.Fatalf("new V array: %v", err)
	}
	if err := c.Store(0, k, v); err != nil {
		t.Fatalf("store layer 0: %v", err)
	}

	state, err := backend.NewArrayFromFloat32([]float32{0.5, -0.5, 1.5, -1.5}, []int{1, 2, 2, 1})
	if err != nil {
		t.Fatalf("new State array: %v", err)
	}
	convState, err := backend.NewArrayFromFloat32([]float32{3.25, -3.25}, []int{1, 2, 1})
	if err != nil {
		t.Fatalf("new ConvState array: %v", err)
	}
	if err := c.StoreState(2, state, convState); err != nil {
		t.Fatalf("store layer 2 state: %v", err)
	}
	// Layer 1 stays uninitialized on purpose.

	// The last position's hidden state travels with the cache: an exact
	// prompt hit reads it back to produce logits without re-running the
	// prompt, so a spill that dropped it would silently cost a full prefill
	// (or worse, produce logits from a stale state).
	hidden, err := backend.NewArrayFromFloat32([]float32{1.5, -2.25, 3.75, 0.5}, []int{1, 1, 4})
	if err != nil {
		t.Fatalf("new hidden array: %v", err)
	}
	c.SetLastHidden(hidden)

	path := filepath.Join(t.TempDir(), "slot.bin")
	if err := c.SaveToDisk(path); err != nil {
		t.Fatalf("SaveToDisk: %v", err)
	}

	loaded, err := LoadKVCacheFromDisk(path, stream, backend)
	if err != nil {
		t.Fatalf("LoadKVCacheFromDisk: %v", err)
	}
	defer loaded.Free()

	if loaded.IsInitialized(1) {
		t.Error("layer 1 should still be uninitialized after round-trip")
	}
	if !loaded.IsInitialized(0) || !loaded.IsInitialized(2) {
		t.Fatal("layers 0 and 2 should be initialized after round-trip")
	}

	l0, err := loaded.Get(0)
	if err != nil {
		t.Fatalf("get layer 0: %v", err)
	}
	gotK, err := l0.K.Float32Data()
	if err != nil {
		t.Fatalf("K.Float32Data: %v", err)
	}
	assertFloat32Equal(t, "K", gotK, []float32{1, 2, 3, 4, 5, 6})
	gotV, err := l0.V.Float32Data()
	if err != nil {
		t.Fatalf("V.Float32Data: %v", err)
	}
	assertFloat32Equal(t, "V", gotV, []float32{7, 8, 9, 10, 11, 12})

	l2, err := loaded.Get(2)
	if err != nil {
		t.Fatalf("get layer 2: %v", err)
	}
	gotState, err := l2.State.Float32Data()
	if err != nil {
		t.Fatalf("State.Float32Data: %v", err)
	}
	assertFloat32Equal(t, "State", gotState, []float32{0.5, -0.5, 1.5, -1.5})
	gotConvState, err := l2.ConvState.Float32Data()
	if err != nil {
		t.Fatalf("ConvState.Float32Data: %v", err)
	}
	assertFloat32Equal(t, "ConvState", gotConvState, []float32{3.25, -3.25})

	if loaded.LastHidden() == nil {
		t.Fatal("hidden state did not survive the round-trip")
	}
	gotHidden, err := loaded.LastHidden().Float32Data()
	if err != nil {
		t.Fatalf("hidden Float32Data: %v", err)
	}
	assertFloat32Equal(t, "hidden", gotHidden, []float32{1.5, -2.25, 3.75, 0.5})
}

// TestKVCacheSpillRejectsOldVersion guards the format boundary: version 2
// appended the hidden-state record, so a version 1 file has to be rejected
// rather than read with the wrong layout.
func TestKVCacheSpillRejectsOldVersion(t *testing.T) {
	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		t.Skip("no tensor backend available on this platform")
	}
	stream, err := backend.DefaultGPUStream()
	if err != nil {
		t.Fatalf("get stream: %v", err)
	}

	path := filepath.Join(t.TempDir(), "v1.bin")
	raw := []byte{'S', 'P', 'K', 'V', 1, 0, 0, 0}
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}
	if _, err := LoadKVCacheFromDisk(path, stream, backend); err == nil {
		t.Fatal("a version 1 spill file was accepted")
	}
}

func assertFloat32Equal(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length = %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d] = %v, want %v (full: got=%v want=%v)", label, i, got[i], want[i], got, want)
		}
	}
}

// TestKVCacheTrimFront checks that trimming keeps the last positions, moves
// the layer's offset so CachedLen still counts the dropped ones, lets the
// layer keep appending, and that the offset survives a spill round trip.
func TestKVCacheTrimFront(t *testing.T) {
	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		t.Skip("no tensor backend available on this platform")
	}
	stream, err := backend.DefaultGPUStream()
	if err != nil {
		t.Fatalf("get stream: %v", err)
	}

	c := NewKVCache(1, stream, backend)
	defer c.Free()
	// Five positions of one head, head dim 1: K = 1..5, V = 10..50.
	k, _ := backend.NewArrayFromFloat32([]float32{1, 2, 3, 4, 5}, []int{1, 1, 5, 1})
	v, _ := backend.NewArrayFromFloat32([]float32{10, 20, 30, 40, 50}, []int{1, 1, 5, 1})
	if err := c.Store(0, k, v); err != nil {
		t.Fatalf("store: %v", err)
	}
	if err := c.TrimFront(0, 2); err != nil {
		t.Fatalf("trim: %v", err)
	}
	if err := c.FlushPending(); err != nil {
		t.Fatalf("flush: %v", err)
	}
	if got := c.CachedLen(); got != 5 {
		t.Fatalf("CachedLen after trim = %d, want 5", got)
	}
	if got := c.Offset(0); got != 3 {
		t.Fatalf("Offset after trim = %d, want 3", got)
	}
	l, _ := c.Get(0)
	kd, _ := l.K.Float32Data()
	assertFloat32Equal(t, "trimmed K", kd, []float32{4, 5})

	nk, _ := backend.NewArrayFromFloat32([]float32{6}, []int{1, 1, 1, 1})
	nv, _ := backend.NewArrayFromFloat32([]float32{60}, []int{1, 1, 1, 1})
	kw, vw, err := c.AppendWindow(0, nk, nv)
	if err != nil {
		t.Fatalf("append: %v", err)
	}
	kwd, _ := kw.Float32Data()
	vwd, _ := vw.Float32Data()
	kw.Free()
	vw.Free()
	assertFloat32Equal(t, "K after append", kwd, []float32{4, 5, 6})
	assertFloat32Equal(t, "V after append", vwd, []float32{40, 50, 60})
	if got := c.CachedLen(); got != 6 {
		t.Fatalf("CachedLen after append = %d, want 6", got)
	}

	path := filepath.Join(t.TempDir(), "trimmed.bin")
	if err := c.SaveToDisk(path); err != nil {
		t.Fatalf("save: %v", err)
	}
	r, err := LoadKVCacheFromDisk(path, stream, backend)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer r.Free()
	if r.Offset(0) != 3 || r.CachedLen() != 6 {
		t.Fatalf("after round trip: offset %d len %d, want 3 and 6", r.Offset(0), r.CachedLen())
	}
	snap := c.SnapshotPrefix()
	defer snap.Free()
	if snap.Offset(0) != 3 {
		t.Fatalf("snapshot offset %d, want 3", snap.Offset(0))
	}
}
