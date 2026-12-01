//go:build cgo && darwin && arm64

package inkling2

import (
	"context"
	"runtime"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestEngineGenerate runs the engine's public generation path end to end:
// tokenize, prefill, then decode with the KV cache.
func TestEngineGenerate(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("llm.NewModel: %v", err)
	}
	defer m.Close()

	cfg := llm.GenerateConfig{MaxTokens: 8, Temperature: 0}
	var tokens []int
	err = m.Generate(context.Background(), "The capital of France is", cfg, func(id int) {
		tokens = append(tokens, id)
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(tokens) == 0 {
		t.Fatal("no tokens generated")
	}
	t.Logf("generated %d tokens: %v", len(tokens), tokens)

	// The chat path must stop on the checkpoint's own terminators rather
	// than running into the next role header.
	prompt := m.FormatChatForModel([]llm.ChatMessage{{Role: "user", Content: "What is the capital of France?"}})
	var chat []int
	cfg = llm.GenerateConfig{MaxTokens: 120, Temperature: 0, ThinkingTokens: true}
	if err := m.Generate(context.Background(), prompt, cfg, func(id int) { chat = append(chat, id) }); err != nil {
		t.Fatalf("Generate chat: %v", err)
	}
	text := m.Tokenizer().Decode(chat)
	t.Logf("chat text: %q", text)
	for _, id := range chat {
		if id == 200006 || id == 200010 {
			t.Fatalf("terminator %d surfaced in the output", id)
		}
	}
	// A turn is several <|message_model|> segments (thought, then text or
	// tool calls); the turn is over when the next role's header would start.
	if strings.Contains(text, "<|message_user|>") || strings.Contains(text, "<|message_system|>") || strings.Contains(text, "<|message_tool|>") {
		t.Errorf("chat output ran past the turn into the next role: %q", text)
	}
	if !strings.Contains(text, "<|content_text|>") || !strings.Contains(text, "Paris") {
		t.Errorf("chat output never reached the answer: %q", text)
	}
}
