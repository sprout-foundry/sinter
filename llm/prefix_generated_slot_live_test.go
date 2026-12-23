//go:build cgo && darwin && arm64

package llm

import (
	"context"
	"os"
	"testing"
)

// TestGeneratedSlotServesNextTurnLiveModel checks that the turn after a
// decode resumes after the reply rather than after the prompt, and that the
// matched slot's paired prompt slot is dropped. Skips when
// SINTER_MTP_PARITY_MODEL isn't set.
func TestGeneratedSlotServesNextTurnLiveModel(t *testing.T) {
	t.Setenv("SINTER_PREFIX_DISK", "0")
	// A prompt this short would decode compiled, which stores no slot.
	t.Setenv("SINTER_COMPILED_DECODE", "0")
	dir := os.Getenv("SINTER_MTP_PARITY_MODEL")
	if dir == "" {
		t.Skip("SINTER_MTP_PARITY_MODEL not set")
	}
	for _, pipeline := range []string{"0", "1"} {
		t.Run("pipeline="+pipeline, func(t *testing.T) {
			t.Setenv("SINTER_PIPELINE_DECODE", pipeline)
			generatedSlotServesNextTurn(t, dir)
		})
	}
}

func generatedSlotServesNextTurn(t *testing.T, dir string) {
	m, err := NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()
	cfg := DefaultGenerateConfig()
	cfg.MaxTokens = 48
	cfg.Temperature = 0
	cfg.RepetitionPenalty = 0

	msgs := []ChatMessage{
		{Role: "system", Content: "You are a terse assistant that answers questions about Go code."},
		{Role: "user", Content: "Explain what sort.Float64s does, in two sentences."},
	}
	prompt1 := m.tokenizer.Encode(m.FormatChatForModel(msgs))
	reply, err := m.GenerateText(context.Background(), m.FormatChatForModel(msgs), cfg)
	if err != nil {
		t.Fatalf("turn 1: %v", err)
	}
	if len(m.prefixSlots) != 2 || m.prefixSlots[1].partner != m.prefixSlots[0] {
		t.Fatalf("want a prompt slot paired with a generated slot, got %d slots", len(m.prefixSlots))
	}
	msgs = append(msgs,
		ChatMessage{Role: "assistant", Content: reply},
		ChatMessage{Role: "user", Content: "And what does it do with NaN values?"},
	)
	prompt2 := m.FormatChatForModel(msgs)
	shared, idx := m.bestPrefixSlot(m.tokenizer.Encode(prompt2), "")
	if idx != 1 || shared <= len(prompt1) {
		t.Fatalf("turn 2 matched slot %d sharing %d tokens; want the generated slot, past the %d-token prompt", idx, shared, len(prompt1))
	}
	out, err := m.GenerateText(context.Background(), prompt2, cfg)
	if err != nil {
		t.Fatalf("turn 2: %v", err)
	}
	for _, s := range m.prefixSlots {
		if s.tokens != nil && len(s.tokens) <= len(prompt1) {
			t.Fatalf("turn 1's prompt slot survived the generated slot's match")
		}
	}
	t.Logf("shared %d of turn 1's %d prompt tokens; turn 2: %q", shared, len(prompt1), out)
}
