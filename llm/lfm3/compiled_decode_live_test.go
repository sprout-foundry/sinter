//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package lfm3

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sprout-foundry/sinter/llm"
)

// compiledDecodeLongPrompt exceeds the sliding window, so the first decoded
// token already attends through a moving window and the conv windows have
// shifted many times.
const compiledDecodeLongPrompt = `You are a meticulous assistant. Below is a technical passage; after it, answer the user's question in detail.

Passage:
The transformer architecture replaced recurrence with attention, letting every token consult every other token in a sequence in parallel. Training therefore scales with hardware rather than sequence-order dependencies, which is what made large language models practical. The cost is memory: attention stores keys and values for every past token, so a long context consumes memory linear in its length. Sliding-window attention bounds that cost by restricting each query to the most recent tokens, and hybrid models interleave such local layers with a few global ones so information can still travel across the whole sequence. Convolutional layers offer another kind of locality: a short depthwise convolution summarizes the immediately preceding tokens and carries a tiny rolling state, which is cheap at decode time because only one new position is processed per step. Position information is injected with rotary embeddings, which rotate query and key vectors by an angle proportional to their position so that dot products depend on relative distance. Quantization reduces the weight footprint further by storing fewer bits per parameter, trading a small amount of accuracy for a large drop in memory bandwidth, which is usually the bottleneck when generating one token at a time on a laptop GPU.

Question: Explain, step by step, how a hybrid model with local and global layers processes a single new token during generation. Cover the attention layers, the convolutional layers, and why the per-token cost stays nearly flat as the context grows.`

const compiledDecodeShortPrompt = "Write a long, detailed essay about the history of computing, from Babbage to the present day."

// compiledRun generates greedily through the engine with compiled decode
// on or off. The engine only engages GPU argmax — and therefore compiled
// decode — when temperature AND repetition penalty are both zero.
func compiledRun(t *testing.T, dir, prompt string, compiled bool, maxTokens int) []int {
	t.Helper()
	t.Setenv("SINTER_COMPILED_DECODE", map[bool]string{true: "1", false: "0"}[compiled])
	m, err := llm.NewModel(dir)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	defer m.Close()
	cfg := llm.DefaultGenerateConfig()
	cfg.Temperature = 0
	cfg.RepetitionPenalty = 0
	cfg.MaxTokens = maxTokens
	cfg.IgnoreEOS = true
	ids := []int{}
	p := m.FormatChatForModel([]llm.ChatMessage{{Role: "user", Content: prompt}})
	if err := m.Generate(context.Background(), p, cfg, func(id int) { ids = append(ids, id) }); err != nil {
		t.Fatalf("Generate (compiled=%v): %v", compiled, err)
	}
	return ids
}

func firstDiff(a, b []int) int {
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] != b[i] {
			return i
		}
	}
	if len(a) != len(b) {
		return min(len(a), len(b))
	}
	return -1
}

// TestLFM3CompiledDecodeParityLive follows the engine-level compiled parity
// standard (llm.TestCompiledDecodeParityLiveModel): the compiled path must
// run, be self-deterministic, and produce coherent output. Token identity
// with eager is asserted only on the short prompt, where no near-tie
// appears in practice; on the long prompt the two paths legitimately diverge
// at a close argmax because eager attends over a sliced window and compiled
// over a masked fixed-capacity buffer, and MLX's attention kernel
// accumulates bf16 partial sums in a shape-dependent order.
func TestLFM3CompiledDecodeParityLive(t *testing.T) {
	dir := liveModelDir(t)
	tok, err := llm.LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadTokenizer: %v", err)
	}

	// Short prompt, generation crosses the sliding-window boundary.
	eagerShort := compiledRun(t, dir, compiledDecodeShortPrompt, false, 300)
	compiledShort := compiledRun(t, dir, compiledDecodeShortPrompt, true, 300)
	if len(eagerShort) != 300 || len(compiledShort) != 300 {
		t.Fatalf("expected 300 tokens each, got eager %d compiled %d", len(eagerShort), len(compiledShort))
	}
	if d := firstDiff(eagerShort, compiledShort); d >= 0 {
		t.Fatalf("short prompt: token %d differs (eager %d, compiled %d)\n  eager:    %q\n  compiled: %q",
			d, eagerShort[d], compiledShort[d], truncForLog(tok.Decode(eagerShort[:d]), 200), truncForLog(tok.Decode(compiledShort[:d]), 200))
	}

	// Long prompt: compiled must run (not fall back), be deterministic, and
	// be coherent. Agreement with eager is reported, not asserted.
	eagerLong := compiledRun(t, dir, compiledDecodeLongPrompt, false, 256)
	compiledLong := compiledRun(t, dir, compiledDecodeLongPrompt, true, 256)
	compiledAgain := compiledRun(t, dir, compiledDecodeLongPrompt, true, 256)
	if len(compiledLong) != 256 || len(compiledAgain) != 256 {
		t.Fatalf("expected 256 tokens, got %d and %d", len(compiledLong), len(compiledAgain))
	}
	if d := firstDiff(compiledLong, compiledAgain); d >= 0 {
		t.Fatalf("compiled decode is not deterministic: token %d differs across runs (%d vs %d)", d, compiledLong[d], compiledAgain[d])
	}
	text := tok.Decode(compiledLong)
	if strings.TrimSpace(text) == "" {
		t.Fatalf("compiled decode produced no text")
	}
	if d := firstDiff(eagerLong, compiledLong); d >= 0 {
		t.Logf("long prompt: eager and compiled agree for %d tokens, then hit a close argmax (eager %d, compiled %d)", d, eagerLong[d], compiledLong[d])
	} else {
		t.Logf("long prompt: eager and compiled agree on all 256 tokens")
	}
	t.Logf("compiled text: %q", truncForLog(text, 200))
}

// TestLFM3CompiledDecodeBenchLive reports steady-state greedy throughput
// for both paths. Decode speed excludes prefill and the compile step by
// timing only after the first token.
func TestLFM3CompiledDecodeBenchLive(t *testing.T) {
	if testing.Short() {
		t.Skip("bench in -short")
	}
	dir := liveModelDir(t)
	bench := func(prompt string, compiled bool) (float64, float64) {
		t.Helper()
		t.Setenv("SINTER_COMPILED_DECODE", map[bool]string{true: "1", false: "0"}[compiled])
		m, err := llm.NewModel(dir)
		if err != nil {
			t.Fatalf("NewModel: %v", err)
		}
		defer m.Close()
		cfg := llm.DefaultGenerateConfig()
		cfg.Temperature = 0
		cfg.RepetitionPenalty = 0
		cfg.MaxTokens = 257
		cfg.IgnoreEOS = true
		p := m.FormatChatForModel([]llm.ChatMessage{{Role: "user", Content: prompt}})
		var first, last time.Time
		n := 0
		start := time.Now()
		err = m.Generate(context.Background(), p, cfg, func(int) {
			now := time.Now()
			if n == 0 {
				first = now
			}
			last = now
			n++
		})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		prefill := first.Sub(start).Seconds()
		decode := last.Sub(first).Seconds()
		return float64(promptTokens(t, dir, p)) / prefill, float64(n-1) / decode
	}
	for _, c := range []struct{ name, prompt string }{
		{"short", compiledDecodeShortPrompt},
		{"long", compiledDecodeLongPrompt},
	} {
		pe, de := bench(c.prompt, false)
		pc, dc := bench(c.prompt, true)
		t.Logf("%-5s eager:    prefill %6.0f tok/s  decode %6.1f tok/s", c.name, pe, de)
		t.Logf("%-5s compiled: prefill %6.0f tok/s  decode %6.1f tok/s", c.name, pc, dc)
	}
}

func promptTokens(t *testing.T, dir, s string) int {
	t.Helper()
	tok, err := llm.LoadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadTokenizer: %v", err)
	}
	return len(tok.Encode(s))
}

func truncForLog(s string, n int) string {
	s = strings.ReplaceAll(s, "\n", " ")
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
