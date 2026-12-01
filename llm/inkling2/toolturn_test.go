//go:build cgo && darwin && arm64

package inkling2

import (
	"context"
	"runtime"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
)

// TestCompiledLogitsUnpadded checks that the compiled decode step hands out
// logits truncated to the unpadded vocabulary, like the eager path does. The
// checkpoint pads the vocab; before the slice, the compiled argmax ran over
// the pad rows too and a near-tie could select a token id the tokenizer
// cannot decode, which showed up as malformed tool-call JSON.
func TestCompiledLogitsUnpadded(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	b, s := testBackend(t)
	defer s.Free()
	m, err := Load(dir, b, s)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.FreeWeights()
	unpadded := m.cfg.UnpaddedVocabSize
	if unpadded <= 0 {
		t.Skip("config has no unpadded_vocab_size")
	}

	cache := llm.NewKVCache(m.CacheSlots(), s, b)
	defer cache.Free()
	seq := make([]int32, 8)
	for i := range seq {
		seq[i] = int32(9707 + (i*37)%500)
	}
	ids, err := b.NewArrayFromInt32(seq, []int{1, len(seq)})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.ForwardPrefill(ids, len(seq), cache); err != nil {
		t.Fatal(err)
	}
	ids.Free()
	if err := m.PrepareCompiledDecode(len(seq), 4, cache); err != nil {
		t.Fatalf("PrepareCompiledDecode: %v", err)
	}
	defer m.ReleaseCompiledDecode()

	tokArr, err := b.NewArrayFromInt64([]int64{int64(seq[len(seq)-1])}, []int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	defer tokArr.Free()
	next, err := m.ForwardDecodeCompiled(tokArr, len(seq))
	if err != nil {
		t.Fatalf("ForwardDecodeCompiled: %v", err)
	}
	defer next.Free()
	id, err := next.Int64Data()
	if err != nil {
		t.Fatal(err)
	}
	if id[0] < 0 || int(id[0]) >= unpadded {
		t.Fatalf("compiled step emitted token %d outside the unpadded vocab [0,%d)", id[0], unpadded)
	}

	// The traced body's logits must be the truncated tensor, not the padded
	// one; check through the shared helper that exposes them.
	tokArr.Free()
	tokArr, err = b.NewArrayFromInt64([]int64{id[0]}, []int{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	logits, err := compiledStepLogits(m, tokArr, len(seq)+1)
	if err != nil {
		t.Fatalf("compiledStepLogits: %v", err)
	}
	defer logits.Free()
	n := 1
	for _, d := range logits.Shape() {
		n *= d
	}
	if n != unpadded {
		t.Fatalf("compiled logits have %d entries, want the unpadded vocab %d", n, unpadded)
	}
}

// TestToolTurnGeneratesCall runs a tool-eliciting prompt through the default
// Generate path (compiled decode, EOS respected, thinking hidden) and
// requires a well-formed invoke_tool_json call in the visible output. This
// is the end-to-end guard for the stop-token fix: <|end_message|> ends every
// segment of an Inkling turn, so treating it as EOS cut the turn off at the
// end of the thought and the call was never generated.
func TestToolTurnGeneratesCall(t *testing.T) {
	dir := modelDir(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	tools := []llm.ToolSpec{{
		Name:        "read_file",
		Description: "Read a file from the repo.",
		Parameters:  []byte(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`),
	}}
	msgs := []llm.ChatMessage{
		{Role: "system", Content: "You are a software engineering agent. Use tools to act on the repo."},
		{Role: "user", Content: "Read the file src/config.go and tell me the default port."},
	}
	prompt, ok := m.FormatChatTools(msgs, tools)
	if !ok {
		t.Fatal("FormatChatTools returned ok=false")
	}
	cfg := llm.GenerateConfig{MaxTokens: 400, Temperature: 0}
	var out []int
	if err := m.Generate(context.Background(), prompt, cfg, func(id int) { out = append(out, id) }); err != nil {
		t.Fatal(err)
	}
	text := m.Tokenizer().Decode(out)
	if n := len(out); n < 20 {
		t.Fatalf("turn produced only %d visible tokens: %q", n, text)
	}
	if !strings.Contains(text, "<|content_invoke_tool_json|>") {
		t.Fatalf("no tool call in the generated turn (stopped at the thought?): %q", text)
	}
	i := strings.Index(text, `<|content_invoke_tool_json|>`) + len(`<|content_invoke_tool_json|>`)
	body := text[i:]
	if j := strings.Index(body, "<|"); j >= 0 {
		body = body[:j]
	}
	if !strings.HasPrefix(body, `{"name":"read_file","args":{"path":"src/config.go"}}`) {
		t.Fatalf("malformed tool call: %q", body)
	}
}
