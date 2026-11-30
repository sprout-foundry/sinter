//go:build darwin && arm64 && cgo

package llm_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sprout-foundry/sinter/llm"
	_ "github.com/sprout-foundry/sinter/llm/all"
)

// TestPrefillChunkParityLive pins that chunked prefill (the engine default)
// yields the same greedy tokens as a single-pass prefill. Requires
// SINTER_CHUNK_PARITY_MODEL.
func TestPrefillChunkParityLive(t *testing.T) {
	dir := os.Getenv("SINTER_CHUNK_PARITY_MODEL")
	if dir == "" {
		t.Skip("SINTER_CHUNK_PARITY_MODEL not set")
	}
	tok, err := llm.LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadTokenizer: %v", err)
	}
	prompt := chunkParityPrompt(tok, 6000)

	run := func(chunk string) []int {
		t.Helper()
		t.Setenv("SINTER_PREFILL_CHUNK", chunk)
		m, err := llm.NewModel(dir)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}
		defer m.Close()
		cfg := llm.DefaultGenerateConfig()
		cfg.Temperature = 0
		cfg.RepetitionPenalty = 0
		cfg.MaxTokens = 64
		ids := []int{}
		if err := m.Generate(t.Context(), prompt, cfg, func(id int) { ids = append(ids, id) }); err != nil {
			t.Fatalf("Generate (chunk=%s): %v", chunk, err)
		}
		return ids
	}
	one := run("0")
	chunked := run("2048")
	if len(one) != len(chunked) {
		t.Fatalf("token count differs: single-pass %d, chunked %d", len(one), len(chunked))
	}
	for i := range one {
		if one[i] != chunked[i] {
			t.Fatalf("token %d differs: single-pass %d (%q), chunked %d (%q)\n  single-pass: %q\n  chunked:    %q",
				i, one[i], tok.Decode([]int{one[i]}), chunked[i], tok.Decode([]int{chunked[i]}),
				tok.Decode(one[:i]), tok.Decode(chunked[:i]))
		}
	}
	t.Logf("prompt %d tokens: single-pass and chunked agree on all %d generated tokens", len(tok.Encode(prompt)), len(one))
}

// TestPrefillChunkParityDeltaLive covers the prefix-cache delta path: a
// warm slot, then a request that extends it by thousands of tokens. This
// is the shape of every agent turn after the first (cached system prompt +
// new tool output), and the delta must chunk exactly like a fresh prompt.
// Requires SINTER_CHUNK_PARITY_MODEL.
func TestPrefillChunkParityDeltaLive(t *testing.T) {
	dir := os.Getenv("SINTER_CHUNK_PARITY_MODEL")
	if dir == "" {
		t.Skip("SINTER_CHUNK_PARITY_MODEL not set")
	}
	tok, err := llm.LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadTokenizer: %v", err)
	}
	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()

	base := "You are a precise assistant. Answer in one short sentence.\nUser: summarize the following text.\n"
	long := chunkParityPrompt(tok, 6000)
	if err := m.WarmSystemPrefix(base); err != nil {
		t.Fatalf("WarmSystemPrefix: %v", err)
	}

	run := func(chunk string) []int {
		t.Helper()
		t.Setenv("SINTER_PREFILL_CHUNK", chunk)
		cfg := llm.DefaultGenerateConfig()
		cfg.Temperature = 0
		cfg.RepetitionPenalty = 0
		cfg.MaxTokens = 64
		ids := []int{}
		if err := m.Generate(t.Context(), base+long, cfg, func(id int) { ids = append(ids, id) }); err != nil {
			t.Fatalf("Generate (chunk=%s): %v", chunk, err)
		}
		return ids
	}
	one := run("0")
	chunked := run("2048")
	if len(one) != len(chunked) {
		t.Fatalf("token count differs: single-pass %d, chunked %d", len(one), len(chunked))
	}
	for i := range one {
		if one[i] != chunked[i] {
			t.Fatalf("token %d differs: single-pass %d (%q), chunked %d (%q)",
				i, one[i], tok.Decode([]int{one[i]}), chunked[i], tok.Decode([]int{chunked[i]}))
		}
	}
	t.Logf("delta over warm prefix, prompt %d tokens: single-pass and chunked agree on all %d generated tokens", len(tok.Encode(base+long)), len(one))
}

func chunkParityPrompt(tok *llm.Tokenizer, target int) string {
	const para = "The committee reviewed the proposal in detail and found that the estimated cost had been understated by a wide margin, largely because maintenance had been omitted from the estimate. Several members argued that the schedule was also unrealistic given the staffing available during the summer months. After a long discussion the committee agreed to table the decision until the next meeting and asked the authors to revise both the budget and the timeline. "
	var b strings.Builder
	for len(tok.Encode(b.String())) < target {
		b.WriteString(para)
	}
	return b.String()
}
