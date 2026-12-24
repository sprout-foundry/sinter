//go:build cgo && darwin && arm64

package inkling2

import (
	"context"
	"runtime"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestThinkingLoopRecovers seeds a thinking block with three copies of one
// line, which greedy decoding keeps copying. The engine must cut the loop
// well inside the budget and, with RecoverThinking, close the block and
// answer instead of returning nothing.
func TestThinkingLoopRecovers(t *testing.T) {
	dir := modelDir(t)
	t.Setenv("SINTER_PREFIX_DISK", "0")
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("llm.NewModel: %v", err)
	}
	defer m.Close()

	prompt := m.FormatChatForModel([]llm.ChatMessage{{Role: "user", Content: "Is there a bug in a Mode function that breaks ties toward the smaller value, starting from best=0.0 and bestN=0? Answer briefly."}})
	if !strings.HasSuffix(prompt, "<|content_thinking|>") {
		t.Fatalf("generation prompt no longer opens a thinking block: %q", prompt[max(0, len(prompt)-80):])
	}
	line := "Actually wait — there's a subtle bug in Mode: if the tie is between values where the smallest is 0.0 and bestN starts at 0... fine.\n\n"
	prompt += "Let me check the tie logic.\n\n" + strings.Repeat(line, 3)

	cfg := llm.GenerateConfig{MaxTokens: 1500, MaxThinkingTokens: 1024, RecoverThinking: true}
	var visible []int
	if err := m.Generate(context.Background(), prompt, cfg, func(id int) { visible = append(visible, id) }); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	span, copies, ok := m.ThinkingLoop()
	if !ok || copies != 4 || !strings.Contains(span, "subtle bug in Mode") {
		t.Fatalf("loop not reported: ok=%v copies=%d span=%q", ok, copies, span)
	}
	if m.ThinkingBudgetExhausted() {
		t.Error("the recovered run must not report an exhausted budget")
	}
	text := m.DecodeTokenIDs(visible)
	if !strings.Contains(text, "<|content_text|>") || strings.Contains(text, "subtle bug in Mode: if the tie") {
		t.Fatalf("expected an answer after the closed thinking block, got %q", text)
	}
	t.Logf("answer: %q", text)
}
