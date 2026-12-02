//go:build cgo && darwin && arm64

package inkling2

import (
	"context"
	"runtime"
	"testing"
	"time"

	"github.com/sprout-foundry/sinter/llm"
)

// TestThinkingBudgetEndsGenerateWithNilCallback pins the thinking bound on
// a real decode loop with no onToken callback: every decode path must run
// the token filter (which does the budget accounting) regardless of whether
// a caller wants the tokens. Otherwise a nil callback would run a looping
// generation to MaxTokens in silence — the failure the bound exists to stop.
func TestThinkingBudgetEndsGenerateWithNilCallback(t *testing.T) {
	dir := modelDir(t)
	t.Setenv("SINTER_PREFIX_DISK", "0")
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()
	// The cue opens a thinking block, so the whole generation is counted.
	prompt := m.FormatChat([]llm.ChatMessage{
		{Role: "system", Content: "Think step by step at length before answering."},
		{Role: "user", Content: "What is 2+2?"},
	})
	cfg := llm.DefaultGenerateConfig()
	cfg.Temperature = 0
	cfg.MaxTokens = 4000
	cfg.MaxThinkingTokens = 32

	start := time.Now()
	if err := m.Generate(context.Background(), prompt, cfg, nil); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if !m.ThinkingBudgetExhausted() {
		t.Fatal("nil onToken: thinking budget must still end the generation")
	}
	if el := time.Since(start); el > 2*time.Minute {
		t.Errorf("budget of 32 thinking tokens took %s; the loop did not stop promptly", el)
	}
}
