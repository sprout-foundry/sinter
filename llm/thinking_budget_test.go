//go:build arm64 && cgo && (darwin || (linux && ggml))

package llm

import "testing"

// TestThinkingBudgetStopsGeneration pins the MaxThinkingTokens bound: once a
// generation has spent more than the budget inside its thinking block, the
// next stop-token check ends the run, so a model that never emits its close
// marker cannot decode the whole output budget in silence. With no bound
// (0) the same token stream is not stopped.
func TestThinkingBudgetStopsGeneration(t *testing.T) {
	newModel := func() *Model {
		tok := &Tokenizer{specialTokens: map[string]int{
			"<think>":    3,
			"</think>":   4,
			"<|im_end|>": 2,
		}}
		m := &Model{tokenizer: tok}
		m.initThinking()
		return m
	}
	inside := func(m *Model, cfg GenerateConfig) {
		m.inThinkBlock = true
		for i := 0; i < 100; i++ {
			m.shouldFilterToken(1000+i, cfg)
		}
	}

	m := newModel()
	inside(m, GenerateConfig{MaxThinkingTokens: 50})
	if !m.thinkBudgetHit {
		t.Fatal("budget of 50 not hit after 100 thinking tokens")
	}
	if !m.isStopToken(1000) {
		t.Error("generation must stop once the thinking budget is exhausted")
	}
	if m.thinkTokens < 50 {
		t.Errorf("thinkTokens=%d, want at least the budget of 50", m.thinkTokens)
	}
	// The accessor reports the end-of-run snapshot, not the live flag.
	m.lastThinkBudgetHit = m.thinkBudgetHit
	if !m.ThinkingBudgetExhausted() {
		t.Error("ThinkingBudgetExhausted must report the exhausted budget")
	}
	m.lastThinkBudgetHit = false
	if m.ThinkingBudgetExhausted() {
		t.Error("ThinkingBudgetExhausted must read the snapshot, not the live flag")
	}

	m = newModel()
	inside(m, GenerateConfig{})
	if m.thinkBudgetHit {
		t.Error("no bound (0) must never trip the budget")
	}
	if m.isStopToken(1000) {
		t.Error("ordinary token reported as a stop with no bound set")
	}

	m = newModel()
	inside(m, GenerateConfig{MaxThinkingTokens: 100})
	if m.thinkBudgetHit {
		t.Error("budget of exactly 100 must not trip on the 100th token")
	}

	// Answer tokens outside a thinking block never count toward the bound.
	m = newModel()
	cfg := GenerateConfig{MaxThinkingTokens: 5}
	m.inThinkBlock = true
	for i := 0; i < 5; i++ {
		m.shouldFilterToken(1000+i, cfg)
	}
	m.shouldFilterToken(4, cfg) // </think> closes the block
	if m.inThinkBlock {
		t.Fatal("</think> must close the thinking block")
	}
	for i := 0; i < 50; i++ {
		if m.shouldFilterToken(2000+i, cfg) {
			t.Fatalf("answer token %d must reach the caller", 2000+i)
		}
	}
	if m.thinkBudgetHit {
		t.Error("answer tokens must not trip the thinking budget")
	}
}
