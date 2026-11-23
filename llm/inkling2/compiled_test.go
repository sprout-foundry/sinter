//go:build cgo && darwin && arm64

package inkling2

import (
	"runtime"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestCompiledMatchesEager greedy-decodes the same prompt through the eager
// and compiled paths and requires identical tokens. Several steps are needed:
// state written back by one step (K/V rows, conv windows) is only read by the
// next, so a single step cannot catch a bad write-back.
func TestCompiledMatchesEager(t *testing.T) {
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

	// A prompt whose first 32 greedy steps have no near-tied logits, so
	// bf16 reduction order cannot flip a token.
	seq := make([]int32, 16)
	for i := range seq {
		seq[i] = int32(9707 + (i*37)%500)
	}
	const steps = 32

	prefill := func() (*llm.KVCache, int) {
		cache := llm.NewKVCache(m.CacheSlots(), s, b)
		ids, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
		if err != nil {
			t.Fatalf("ids: %v", err)
		}
		defer ids.Free()
		logits, err := m.ForwardPrefill(ids, len(seq), cache)
		if err != nil {
			t.Fatalf("prefill: %v", err)
		}
		return cache, argmax(logits)
	}

	eagerCache, tok := prefill()
	defer eagerCache.Free()
	want := []int{tok}
	for i := 0; i < steps; i++ {
		if tok, err = m.ForwardDecodeArgmax(tok, len(seq)+i, eagerCache); err != nil {
			t.Fatalf("eager step %d: %v", i, err)
		}
		want = append(want, tok)
	}

	compCache, tok := prefill()
	defer compCache.Free()
	if err := m.PrepareCompiledDecode(len(seq), steps, compCache); err != nil {
		t.Fatalf("PrepareCompiledDecode: %v", err)
	}
	defer m.ReleaseCompiledDecode()

	got := []int{tok}
	tokArr, err := b.NewArrayFromInt64([]int64{int64(tok)}, []int{1, 1})
	if err != nil {
		t.Fatalf("tok: %v", err)
	}
	for i := 0; i < steps; i++ {
		next, err := m.ForwardDecodeCompiled(tokArr, len(seq)+i)
		tokArr.Free()
		if err != nil {
			t.Fatalf("compiled step %d: %v", i, err)
		}
		tokArr = next
		data, err := next.Int64Data()
		if err != nil {
			t.Fatalf("read compiled argmax: %v", err)
		}
		got = append(got, int(data[0]))
	}
	tokArr.Free()

	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("step %d: compiled %d != eager %d\neager    %v\ncompiled %v", i, got[i], want[i], want, got)
		}
	}
}
