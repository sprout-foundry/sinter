//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

// storeGeneratedSlot stores a second slot for the conversation that just
// decoded: its prompt plus the generated tokens fed back during decode. An
// agent's next request replays that reply and appends a tool result, so it
// resumes after the reply instead of prefilling it again. The slot is paired
// with promptSlot, which still serves a next request whose history renders
// the reply differently (a template that drops the reasoning, say); the next
// request keeps whichever one it matches. Eager decode only: the cache must
// hold exactly the prompt and every generated token but the last, which was
// never fed.
func (m *Model) storeGeneratedSlot(promptSlot *prefixSlot, cache *KVCache, promptIDs, generated []int) {
	fed := len(generated) - 1
	if promptSlot == nil || promptSlot.protected || fed < 1 || m.maxPrefixSlots() < 3 {
		return
	}
	n := len(promptIDs) + fed
	if n > m.maxPrefixLenTokens() || cache.SeqLen() != n {
		return
	}
	snap, err := cache.SnapshotForSlot()
	if err != nil {
		return
	}
	// The cache's hidden state is the prompt's last position, not the last
	// fed token's: an exact hit on this slot has to prefill again.
	snap.SetLastHidden(nil)
	tokens := append(append(make([]int, 0, n), promptIDs...), generated[:fed]...)
	idx := m.storePrefixSlot(-1, tokens, promptSlot.imageKey, promptSlot.posDelta, snap)
	slot := m.prefixSlots[idx]
	slot.partner, promptSlot.partner = promptSlot, slot
	m.spillIdleSlots(idx)
}

// settlePartner drops the other half of the matched slot's pair, which the
// match has made stale, and returns idx adjusted for the removal.
func (m *Model) settlePartner(idx int) int {
	if idx < 0 {
		return idx
	}
	slot := m.prefixSlots[idx]
	partner := slot.partner
	if partner == nil {
		return idx
	}
	slot.partner, partner.partner = nil, nil
	for i, s := range m.prefixSlots {
		if s != partner {
			continue
		}
		m.releaseSlotStorage(s)
		m.prefixSlots = append(m.prefixSlots[:i], m.prefixSlots[i+1:]...)
		if i < idx {
			idx--
		}
		break
	}
	return idx
}
