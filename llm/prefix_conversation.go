//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"os"
	"path/filepath"
)

// maxPersistedConversations bounds the conv-* files a model keeps on disk.
// They are counted apart from the warm prefixes so a resumed conversation
// can never evict the system prefix every conversation shares.
const maxPersistedConversations = 2

// SaveConversation writes a conversation slot under a conv-* name and
// removes the store's older slots for the same conversation: any whose
// tokens are a prefix of e's is superseded by it.
func (s *prefixStore) SaveConversation(e prefixStoreEntry, cache *KVCache) error {
	dst := filepath.Join(s.dir, "conv-"+s.entryHash(e)+".bin")
	if err := s.write(dst, e, cache); err != nil {
		return err
	}
	convs, _ := filepath.Glob(filepath.Join(s.dir, "conv-*.bin"))
	kept := convs[:0]
	for _, path := range convs {
		if path == dst {
			kept = append(kept, path)
			continue
		}
		old, err := readPrefixHeader(path)
		if err == nil && old.imageKey == e.imageKey && len(old.tokens) <= len(e.tokens) &&
			longestCommonPrefix(old.tokens, e.tokens) == len(old.tokens) {
			_ = os.Remove(path)
			continue
		}
		kept = append(kept, path)
	}
	evictOldest(kept, maxPersistedConversations)
	return nil
}

// persistConversation saves the most recently used conversation slot to the
// store so the next process resuming it delta-prefills from its end. Runs on
// the GPU thread from Close. SINTER_PERSIST_CONVERSATION=0 turns it off.
func (m *Model) persistConversation() {
	if m.prefixStore == nil || os.Getenv("SINTER_PERSIST_CONVERSATION") == "0" {
		return
	}
	var latest *prefixSlot
	for _, slot := range m.prefixSlots {
		if slot.protected || slot.imageKey != "" || slot.posDelta != 0 {
			continue
		}
		if latest == nil || slot.lastUsed > latest.lastUsed {
			latest = slot
		}
	}
	if latest == nil || len(latest.tokens) < minPrefixReuse {
		return
	}
	cache := latest.cache
	if cache == nil {
		loaded, err := LoadKVCacheFromDisk(latest.diskPath, m.stream, m.backend)
		if err != nil {
			return
		}
		defer loaded.Free()
		cache = loaded
	}
	_ = m.prefixStore.SaveConversation(prefixStoreEntry{tokens: latest.tokens}, cache)
}
