//go:build cgo && darwin && arm64

package llm

import (
	"context"
	"os"
	"testing"
)

// TestPersistedConversationResumesLiveModel checks that a conversation
// continued by a fresh Model from the slot its predecessor persisted at
// Close resumes after the reply, and answers exactly as the predecessor
// would have. Skips when SINTER_MTP_PARITY_MODEL isn't set.
func TestPersistedConversationResumesLiveModel(t *testing.T) {
	dir := os.Getenv("SINTER_MTP_PARITY_MODEL")
	if dir == "" {
		t.Skip("SINTER_MTP_PARITY_MODEL not set")
	}
	t.Setenv("SINTER_CACHE_DIR", t.TempDir())
	// A prompt this short would decode compiled, which stores no reply slot.
	t.Setenv("SINTER_COMPILED_DECODE", "0")
	cfg := DefaultGenerateConfig()
	cfg.MaxTokens = 32
	cfg.Temperature = 0
	cfg.RepetitionPenalty = 0
	msgs := []ChatMessage{
		{Role: "system", Content: "You are a terse assistant that answers questions about Go code."},
		{Role: "user", Content: "Explain what sort.Float64s does, in two sentences."},
	}

	first, err := NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	reply, err := first.GenerateText(context.Background(), first.FormatChatForModel(msgs), cfg)
	if err != nil {
		t.Fatalf("turn 1: %v", err)
	}
	msgs = append(msgs,
		ChatMessage{Role: "assistant", Content: reply},
		ChatMessage{Role: "user", Content: "And what does it do with NaN values?"},
	)
	prompt2 := first.FormatChatForModel(msgs)
	inProcess, err := first.GenerateText(context.Background(), prompt2, cfg)
	if err != nil {
		t.Fatalf("turn 2 in process: %v", err)
	}
	first.Close()

	// The Close above persisted turn 2's slot, which prompt2 does not
	// extend; redo turn 1 so the persisted slot is the one turn 2 resumes.
	t.Setenv("SINTER_CACHE_DIR", t.TempDir())
	again, err := NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	if _, err := again.GenerateText(context.Background(), again.FormatChatForModel(msgs[:2]), cfg); err != nil {
		t.Fatalf("turn 1 again: %v", err)
	}
	again.Close()

	resumed, err := NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer resumed.Close()
	ids := resumed.tokenizer.Encode(prompt2)
	entry, _, ok := resumed.prefixStore.Find(ids, "")
	turn1Len := len(resumed.tokenizer.Encode(resumed.FormatChatForModel(msgs[:2])))
	if !ok || len(entry.tokens) <= turn1Len {
		t.Fatalf("no persisted slot past turn 1's %d-token prompt (found %d tokens)", turn1Len, len(entry.tokens))
	}
	out, err := resumed.GenerateText(context.Background(), prompt2, cfg)
	if err != nil {
		t.Fatalf("turn 2 resumed: %v", err)
	}
	if out != inProcess {
		t.Fatalf("resumed turn 2 differs from the in-process one\n resumed:    %q\n in process: %q", out, inProcess)
	}
	t.Logf("resumed from %d of %d tokens: %q", len(entry.tokens), len(ids), out)
}
