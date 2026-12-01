//go:build cgo && darwin && arm64

package inkling2

import (
	"context"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestCompiledDecodeUsedAtLongContext pins that a long prompt still decodes
// on the compiled path. The engine declines compiled decode above a default
// prompt-length cutoff sized for a different architecture; measured on
// Inkling, compiled stays 12% faster than eager at 13K tokens, so the model
// raises the cutoff. Without the override a long-context turn silently
// falls back to eager and gets slower, with no other symptom.
func TestCompiledDecodeUsedAtLongContext(t *testing.T) {
	dir := modelDir(t)
	t.Setenv("SINTER_PREFIX_DISK", "0")
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()

	var sb strings.Builder
	for sb.Len() < 47000 {
		sb.WriteString("func helper() error { if err := doThing(); err != nil { return err }; return nil }\n\n")
	}
	prompt := m.FormatChat([]llm.ChatMessage{
		{Role: "system", Content: sb.String()},
		{Role: "user", Content: "Summarize the file in one sentence."},
	})
	n := len(m.Tokenizer().Encode(prompt))
	if n <= 4096 {
		t.Fatalf("prompt is %d tokens; the test needs more than the engine's 4096-token default cutoff", n)
	}

	var steps atomic.Int32
	compiledStepHook = func() { steps.Add(1) }
	defer func() { compiledStepHook = nil }()

	if err := m.Generate(context.Background(), prompt, llm.GenerateConfig{MaxTokens: 8, Temperature: 0}, nil); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if steps.Load() == 0 {
		t.Fatalf("%d-token prompt took no compiled decode steps; the engine's default cutoff is in force for Inkling", n)
	}
}
