//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestCachePopulated checks that a prefill actually writes KV and conv state
// into every slot the decode path will read.
func TestCachePopulated(t *testing.T) {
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

	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()

	ids, err := b.NewArrayFromInt32([]int32{9707, 198, 100}, []int{1, 3})
	if err != nil {
		t.Fatalf("ids: %v", err)
	}
	defer ids.Free()

	if _, err := m.ForwardPrefill(ids, 3, cache); err != nil {
		t.Fatalf("prefill: %v", err)
	}

	missingKV, missingState := 0, 0
	for slot := 0; slot < m.CacheSlots(); slot++ {
		if !cache.IsInitialized(slot) {
			missingKV++
			t.Logf("slot %d (layer %d) has no KV", slot, m.visits()[slot].layer)
			continue
		}
		kv, hidden, err := cache.GetState(slot)
		if err != nil {
			t.Fatalf("slot %d state: %v", slot, err)
		}
		if kv == nil || hidden == nil {
			missingState++
		}
	}
	t.Logf("slots=%d missingKV=%d missingConvState=%d", m.CacheSlots(), missingKV, missingState)
	if missingKV != 0 {
		t.Errorf("%d slots have no KV", missingKV)
	}
	if missingState != 0 {
		t.Errorf("%d slots have no conv state", missingState)
	}
}
