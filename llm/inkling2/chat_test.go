//go:build cgo && darwin && arm64

package inkling2

import (
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestChatFormat checks the Inkling 2 message framing and the generation cue.
func TestChatFormat(t *testing.T) {
	dir := modelDir(t)
	tok, err := llm.LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadTokenizer: %v", err)
	}

	// The reference template prepends the thinking-effort system message
	// (default 0.9) before the first non-system turn.
	got := tok.FormatChat([]llm.ChatMessage{{Role: "user", Content: "Hi"}})
	want := "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" +
		"<|message_user|><|content_text|>Hi<|end_message|>" +
		"<|message_model|><|content_thinking|>"
	if got != want {
		t.Errorf("FormatChat = %q, want %q", got, want)
	}

	// Roles map to their own headers, and an assistant turn closes with the
	// sampling terminator the reference template uses.
	got = tok.FormatChat([]llm.ChatMessage{
		{Role: "system", Content: "terse"},
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello"},
	})
	for _, frag := range []string{
		"<|message_system|><|content_text|>terse<|end_message|>",
		"<|message_user|><|content_text|>Hi<|end_message|>",
		"<|message_model|><|content_text|>Hello<|end_message|>" +
			"<|content_model_end_sampling|>",
	} {
		if !strings.Contains(got, frag) {
			t.Errorf("FormatChat missing %q in %q", frag, got)
		}
	}

	// The prefix form stops before the generation cue.
	if p := tok.FormatChatPrefix([]llm.ChatMessage{{Role: "user", Content: "Hi"}}); strings.Contains(p, "<|message_model|>") {
		t.Errorf("FormatChatPrefix leaked the generation cue: %q", p)
	}
}

// TestEOSAndStopTokens checks that generation stops on the checkpoint's own
// terminators instead of a Qwen default.
func TestEOSAndStopTokens(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	// config.json eos_token_id is <|content_model_end_sampling|>.
	if cfg.EOSTokenID != 200006 {
		t.Errorf("EOSTokenID = %d, want 200006", cfg.EOSTokenID)
	}
	endMessage := m.Tokenizer().IDOf("<|end_message|>")
	if endMessage != 200010 {
		t.Fatalf("IDOf(<|end_message|>) = %d, want 200010", endMessage)
	}
	// <|end_message|> closes every segment of a turn (the thought, each
	// tool call, the final text); only <|content_model_end_sampling|>
	// ends the turn. A stop on <|end_message|> cuts tool-calling turns
	// off at the end of the thought.
	for _, id := range cfg.StopTokenIDs {
		if id == endMessage {
			t.Errorf("StopTokenIDs = %v, must not contain <|end_message|> (%d)", cfg.StopTokenIDs, endMessage)
		}
	}
}
