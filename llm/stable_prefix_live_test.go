package llm

import (
	"context"
	"os"
	"testing"
)

// TestStablePrefixKeepsTransientTailOutOfCacheLiveModel checks that a
// one-shot trailing message passed outside GenerateConfig.StablePrefix is
// left out of the prefix slot, so the next turn — which drops it — still
// extends the cached prefix. Skips when SINTER_MTP_PARITY_MODEL isn't set.
func TestStablePrefixKeepsTransientTailOutOfCacheLiveModel(t *testing.T) {
	t.Setenv("SINTER_PREFIX_DISK", "0")
	dir := os.Getenv("SINTER_MTP_PARITY_MODEL")
	if dir == "" {
		t.Skip("SINTER_MTP_PARITY_MODEL not set")
	}
	m, err := NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()
	cfg := DefaultGenerateConfig()
	cfg.MaxTokens = 16
	cfg.Temperature = 0
	cfg.RepetitionPenalty = 0

	history := []ChatMessage{
		{Role: "system", Content: "You are a terse assistant."},
		{Role: "user", Content: "Name a prime number."},
	}
	withNudge := append(append([]ChatMessage(nil), history...), ChatMessage{Role: "user", Content: "Reminder: answer in one word."})
	cfg.StablePrefix = m.FormatChatPrefix(history)
	reply, err := m.GenerateText(context.Background(), m.FormatChatForModel(withNudge), cfg)
	if err != nil {
		t.Fatalf("turn 1: %v", err)
	}
	stableIDs := m.tokenizer.Encode(cfg.StablePrefix)
	if len(m.prefixSlots) != 1 || len(m.prefixSlots[0].tokens) != len(stableIDs) {
		t.Fatalf("slot holds %d tokens, want the %d-token stable prefix", len(m.prefixSlots[0].tokens), len(stableIDs))
	}

	next := m.tokenizer.Encode(m.FormatChatForModel(append(history,
		ChatMessage{Role: "assistant", Content: reply},
		ChatMessage{Role: "user", Content: "Another one?"})))
	if shared, idx := m.bestPrefixSlot(next, ""); idx < 0 || shared != len(stableIDs) {
		t.Fatalf("next turn matched %d tokens of slot %d, want the whole %d-token stable prefix", shared, idx, len(stableIDs))
	}
}
