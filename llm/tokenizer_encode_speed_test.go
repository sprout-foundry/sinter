package llm

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func loadLocalQwenTokenizer(tb testing.TB) *Tokenizer {
	tb.Helper()
	home, _ := os.UserHomeDir()
	for _, name := range []string{"qwen3.6-35b-a3b-4bit", "qwen3.5-4b-4bit", "Qwen3.5-2B-4bit"} {
		path := filepath.Join(home, ".sprout-local", "models", name, "tokenizer.json")
		if _, err := os.Stat(path); err != nil {
			continue
		}
		tok, err := LoadTokenizer(path)
		if err != nil {
			tb.Fatalf("LoadTokenizer: %v", err)
		}
		return tok
	}
	tb.Skip("no local Qwen tokenizer present")
	return nil
}

// syntheticAgentPrompt builds a chat-template prompt shaped like an agent
// turn: a long system prompt, tool schemas, and tool results full of code.
func syntheticAgentPrompt(turns int) string {
	var b strings.Builder
	b.WriteString("<|im_start|>system\nYou are a coding agent. Follow the rules below.\n")
	for i := 0; i < 200; i++ {
		fmt.Fprintf(&b, "- Rule %d: prefer small, verifiable edits; run `go test ./...` after changing file_%d.go.\n", i, i)
	}
	b.WriteString("<tools>\n")
	for i := 0; i < 20; i++ {
		fmt.Fprintf(&b, `{"type": "function", "function": {"name": "tool_%d", "description": "Does thing %d with Ünïcødé — and emoji 🚀", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}`+"\n", i, i)
	}
	b.WriteString("</tools><|im_end|>\n")
	for t := 0; t < turns; t++ {
		fmt.Fprintf(&b, "<|im_start|>user\n<tool_response>\nfunc Example%d(xs []float64) (float64, error) {\n\tif len(xs) == 0 {\n\t\treturn 0, ErrEmpty\n\t}\n\treturn xs[0] * %d.5, nil\n}\n</tool_response><|im_end|>\n", t, t)
		fmt.Fprintf(&b, "<|im_start|>assistant\n<think>\nLooking at turn %d.\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nstats_%d.go\n</parameter>\n</function>\n</tool_call><|im_end|>\n", t, t)
	}
	b.WriteString("<|im_start|>assistant\n")
	return b.String()
}

func TestEncodeMatchesReference(t *testing.T) {
	tok := loadLocalQwenTokenizer(t)
	inputs := []string{
		syntheticAgentPrompt(30),
		"<|im_start|><|im_end|>",
		"plain text with no special tokens at all",
		"<think></think><|im_start|>user\nhi<|im_end|>",
		"<|im_start|>user\n   leading spaces\n\n\nnewlines<|im_end|>\n<|endoftext|>",
		"<|im_start|><|im_start|>x<|im_end",
	}
	for i, in := range inputs {
		// Twice: the second pass is served from the word cache.
		for pass := 0; pass < 2; pass++ {
			got, want := tok.Encode(in), tok.encodeReference(in)
			if fmt.Sprint(got) != fmt.Sprint(want) {
				t.Fatalf("input %d pass %d: Encode differs from reference\n got %v\nwant %v", i, pass, got, want)
			}
		}
	}
}

// encodeReference is the original special-token scan: for each segment, the
// earliest occurrence of any special token, longest token on a tie.
func (t *Tokenizer) encodeReference(text string) []int {
	if t.nfcNormalize {
		text = nfcNormalize(text)
	}
	var ids []int
	remaining := text
	for len(remaining) > 0 {
		bestIdx, bestTok, bestID := -1, "", -1
		for tok, id := range t.specialTokens {
			idx := strings.Index(remaining, tok)
			if idx >= 0 && (bestIdx == -1 || idx < bestIdx || (idx == bestIdx && len(tok) > len(bestTok))) {
				bestIdx, bestTok, bestID = idx, tok, id
			}
		}
		if bestIdx == -1 {
			ids = append(ids, t.encodeBPEUncached(remaining)...)
			break
		}
		if bestIdx > 0 {
			ids = append(ids, t.encodeBPEUncached(remaining[:bestIdx])...)
		}
		ids = append(ids, bestID)
		remaining = remaining[bestIdx+len(bestTok):]
	}
	return ids
}

func BenchmarkEncodeAgentPrompt(b *testing.B) {
	tok := loadLocalQwenTokenizer(b)
	prompt := syntheticAgentPrompt(60)
	if p := os.Getenv("SINTER_BENCH_PROMPT"); p != "" {
		data, err := os.ReadFile(p)
		if err != nil {
			b.Fatal(err)
		}
		prompt = string(data)
	}
	b.SetBytes(int64(len(prompt)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tok.Encode(prompt)
	}
}

func BenchmarkEncodeAgentPromptReference(b *testing.B) {
	tok := loadLocalQwenTokenizer(b)
	prompt := syntheticAgentPrompt(60)
	if p := os.Getenv("SINTER_BENCH_PROMPT"); p != "" {
		data, err := os.ReadFile(p)
		if err != nil {
			b.Fatal(err)
		}
		prompt = string(data)
	}
	b.SetBytes(int64(len(prompt)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tok.encodeReference(prompt)
	}
}
