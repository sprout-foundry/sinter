//go:build arm64 && cgo && (darwin || (linux && ggml))

package llm

import "testing"

func TestThinkingLoopPeriod(t *testing.T) {
	span := func(p, base int) []int {
		s := make([]int, p)
		for i := range s {
			s[i] = base + i
		}
		return s
	}
	repeat := func(s []int, n int) []int {
		var out []int
		for range n {
			out = append(out, s...)
		}
		return out
	}
	lead := span(30, 500)
	cases := []struct {
		name   string
		tokens []int
		want   int
	}{
		{"four copies", append(lead, repeat(span(37, 1), 4)...), 37},
		{"three copies", append(lead, repeat(span(37, 1), 3)...), 0},
		{"short span", append(lead, repeat(span(4, 1), 20)...), 12}, // first period >= the minimum
		{"broken copy", append(append(lead, repeat(span(20, 1), 3)...), append(span(19, 1), 99)...), 0},
		{"no repetition", span(400, 1), 0},
		{"span too long", repeat(span(300, 1), 4), 0},
	}
	for _, c := range cases {
		if got := thinkingLoopPeriod(c.tokens); got != c.want {
			t.Errorf("%s: period %d, want %d", c.name, got, c.want)
		}
	}
}

// TestThinkingLoopStopsGeneration feeds a looping thinking block through the
// filter: the run must stop at the fourth copy, long before the budget, and
// record where the first copy ends.
func TestThinkingLoopStopsGeneration(t *testing.T) {
	tok := &Tokenizer{specialTokens: map[string]int{"<think>": 3, "</think>": 4, "<|im_end|>": 2}}
	m := &Model{tokenizer: tok, thinkLoopCut: -1}
	m.initThinking()
	cfg := GenerateConfig{MaxThinkingTokens: 4096}
	m.shouldFilterToken(3, cfg) // <think>
	for i := 0; i < 15; i++ {
		m.shouldFilterToken(500+i, cfg)
	}
	n := 0
	for !m.thinkBudgetHit && n < 1000 {
		m.shouldFilterToken(1000+n%25, cfg)
		n++
	}
	if !m.thinkBudgetHit || !m.isStopToken(1000) {
		t.Fatalf("a looping block was not stopped after %d tokens", n)
	}
	if n != 4*25 {
		t.Errorf("stopped after %d looping tokens, want %d (four 25-token copies)", n, 4*25)
	}
	if want := 1 + 15 + 25; m.thinkLoopCut != want {
		t.Errorf("cut at %d, want %d (the end of the first copy)", m.thinkLoopCut, want)
	}
}
