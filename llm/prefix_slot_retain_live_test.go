package llm_test

import (
	"context"
	"os"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestPrefixSlotSurvivesDecodeLiveModel checks that a retained prefix slot
// is not disturbed by the decode that follows its snapshot: turn 2 restored
// from turn 1's retained slot must match the same run with host-copied slots
// (SINTER_SNAPSHOT_COPY=1). Comparing against a cold full prefill instead
// would trip on chunking noise, not on the slot.
// Skips when SINTER_MTP_PARITY_MODEL isn't set.
func TestPrefixSlotSurvivesDecodeLiveModel(t *testing.T) {
	t.Setenv("SINTER_PREFIX_DISK", "0")
	dir := os.Getenv("SINTER_MTP_PARITY_MODEL")
	if dir == "" {
		t.Skip("SINTER_MTP_PARITY_MODEL not set")
	}
	cfg := llm.DefaultGenerateConfig()
	cfg.MaxTokens = 64
	cfg.Temperature = 0
	cfg.RepetitionPenalty = 0

	twoTurns := func() string {
		m, err := llm.NewModel(dir)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}
		defer m.Close()
		msgs := []llm.ChatMessage{
			{Role: "system", Content: "You are a terse assistant that answers questions about Go code."},
			{Role: "user", Content: "Explain what sort.Float64s does, in two sentences."},
		}
		reply, err := m.GenerateText(context.Background(), m.FormatChatForModel(msgs), cfg)
		if err != nil {
			t.Fatalf("turn 1: %v", err)
		}
		msgs = append(msgs,
			llm.ChatMessage{Role: "assistant", Content: reply},
			llm.ChatMessage{Role: "user", Content: "And what does it do with NaN values?"},
		)
		out, err := m.GenerateText(context.Background(), m.FormatChatForModel(msgs), cfg)
		if err != nil {
			t.Fatalf("turn 2: %v", err)
		}
		return out
	}

	retained := twoTurns()
	t.Setenv("SINTER_SNAPSHOT_COPY", "1")
	copied := twoTurns()
	if retained != copied {
		t.Fatalf("turn 2 from a retained slot diverged from a copied slot\n retained: %q\n copied:   %q", retained, copied)
	}
	t.Logf("parity ok: %q", retained)
}
