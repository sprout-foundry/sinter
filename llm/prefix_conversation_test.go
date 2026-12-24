//go:build darwin && arm64 && cgo

package llm

import (
	"path/filepath"
	"testing"

	"github.com/sprout-foundry/sinter/tensor"
)

func seq(from, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = from + i
	}
	return out
}

// A saved conversation supersedes the store's earlier saves of itself, is
// capped apart from the warm prefixes, and is what Find serves a prompt that
// continues it.
func TestPrefixStoreConversations(t *testing.T) {
	backend := tensor.DetectBackend()
	if backend == nil || !backend.Available() {
		t.Skip("no tensor backend available on this platform")
	}
	stream, err := backend.DefaultGPUStream()
	if err != nil {
		t.Fatalf("get stream: %v", err)
	}
	t.Setenv("SINTER_CACHE_DIR", t.TempDir())
	store := newPrefixStore(fakeModelDir(t))
	cache := testCache(t, backend, stream)
	defer cache.Free()

	warm := seq(1, 8)
	if err := store.Save(prefixStoreEntry{tokens: warm}, cache); err != nil {
		t.Fatal(err)
	}
	turn1 := seq(1, 20)
	turn2 := seq(1, 30)
	for _, toks := range [][]int{turn1, turn2} {
		if err := store.SaveConversation(prefixStoreEntry{tokens: toks}, cache); err != nil {
			t.Fatal(err)
		}
	}
	convs := func() []string {
		files, _ := filepath.Glob(filepath.Join(store.dir, "conv-*.bin"))
		return files
	}
	if n := len(convs()); n != 1 {
		t.Fatalf("turn 2's save left %d conversation files, want 1 (turn 1 superseded)", n)
	}
	entry, _, ok := store.Find(seq(1, 40), "")
	if !ok || len(entry.tokens) != len(turn2) {
		t.Fatalf("Find matched %d tokens, want the %d-token conversation", len(entry.tokens), len(turn2))
	}
	if entry, _, _ := store.Find(seq(1, 25), ""); len(entry.tokens) != len(warm) {
		t.Fatalf("a prompt the conversation does not prefix matched %d tokens, want the warm %d", len(entry.tokens), len(warm))
	}

	for i := 0; i < maxPersistedConversations+2; i++ {
		other := append(append([]int(nil), warm...), seq(1000*(i+1), 10)...)
		if err := store.SaveConversation(prefixStoreEntry{tokens: other}, cache); err != nil {
			t.Fatal(err)
		}
	}
	if n := len(convs()); n > maxPersistedConversations {
		t.Fatalf("store kept %d conversation files, want at most %d", n, maxPersistedConversations)
	}
	if prefixes, _ := filepath.Glob(filepath.Join(store.dir, "prefix-*.bin")); len(prefixes) != 1 {
		t.Fatalf("conversation saves disturbed the warm prefix: %d prefix files", len(prefixes))
	}
}
