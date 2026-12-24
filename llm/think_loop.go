//go:build cgo && ((darwin && arm64) || (linux && ggml && (arm64 || amd64)))

package llm

import (
	"context"
	"log"
)

// A thinking block whose last thinkLoopCopies spans of p tokens are
// identical, for some p in [thinkLoopMinPeriod, thinkLoopMaxPeriod], has
// degenerated into a loop: greedy decoding never leaves one once it is in
// it. Four back-to-back copies of a 10+ token span do not occur in working
// reasoning, and the check trips about a hundred tokens into a loop instead
// of at MaxThinkingTokens.
const (
	thinkLoopCopies    = 4
	thinkLoopMinPeriod = 10
	thinkLoopMaxPeriod = 256
)

// thinkingLoopPeriod returns the span length p when tokens ends in
// thinkLoopCopies consecutive copies of a p-token span, else 0.
func thinkingLoopPeriod(tokens []int) int {
	n := len(tokens)
	for p := thinkLoopMinPeriod; p <= thinkLoopMaxPeriod && p*thinkLoopCopies <= n; p++ {
		looping := true
		for i := n - (thinkLoopCopies-1)*p; i < n; i++ {
			if tokens[i] != tokens[i-p] {
				looping = false
				break
			}
		}
		if looping {
			return p
		}
	}
	return 0
}

// noteThinkingToken records a token generated inside the thinking block and
// ends the generation (through the budget flag isStopToken reads) once the
// block is over budget or looping.
func (m *Model) noteThinkingToken(genCfg GenerateConfig) {
	m.thinkTokens++
	if m.thinkBudgetHit {
		return
	}
	if genCfg.MaxThinkingTokens > 0 && m.thinkTokens > genCfg.MaxThinkingTokens {
		log.Printf("llm: thinking budget exhausted after %d tokens; stopping generation", m.thinkTokens)
		m.thinkBudgetHit = true
		return
	}
	if p := thinkingLoopPeriod(m.genIDs[m.thinkStart:]); p > 0 {
		m.thinkLoopCut = len(m.genIDs) - (thinkLoopCopies-1)*p
		m.lastThinkLoop = m.tokenizer.Decode(m.genIDs[m.thinkLoopCut-p : m.thinkLoopCut])
		log.Printf("llm: thinking looped (%d copies of a %d-token span) after %d tokens; stopping it", thinkLoopCopies, p, m.thinkTokens)
		m.thinkBudgetHit = true
	}
}

// recoveredThinkingTokens bounds a thinking block the model reopens after
// generateClosingThinking closed one; recoveries is how many times a run
// may be closed and continued.
const (
	recoveredThinkingTokens = 512
	recoveries              = 2
)

// generateClosingThinking runs a generation and, when RecoverThinking is set
// and the thinking block was cut (looping or over budget), runs it again
// with the block closed where it was cut, so the model answers from the
// reasoning it has instead of returning nothing. The prefix cache holds the
// prompt, so a continuation prefills only the kept thinking and the marker.
func (m *Model) generateClosingThinking(ctx context.Context, prompt string, parts []ImagePart, genCfg GenerateConfig, onToken func(int)) error {
	m.lastThinkLoop = ""
	err := m.generateLockedParts(ctx, prompt, parts, genCfg, onToken)
	loop := m.lastThinkLoop
	defer func() { m.lastThinkLoop = loop }()
	for range recoveries {
		if err != nil || !genCfg.RecoverThinking || !m.thinkBudgetHit || m.endThinkID <= 0 {
			break
		}
		cut := len(m.genIDs)
		if m.thinkLoopCut >= 0 {
			cut = m.thinkLoopCut
		}
		if genCfg.MaxTokens > 0 {
			genCfg.MaxTokens = max(genCfg.MaxTokens-cut, 1)
		}
		if genCfg.MaxThinkingTokens <= 0 || genCfg.MaxThinkingTokens > recoveredThinkingTokens {
			genCfg.MaxThinkingTokens = recoveredThinkingTokens
		}
		prompt += m.tokenizer.Decode(m.genIDs[:cut]) + m.tokenizer.Decode([]int{m.endThinkID})
		log.Printf("llm: closing the thinking block after %d tokens and continuing to the answer", cut)
		err = m.generateLockedParts(ctx, prompt, parts, genCfg, onToken)
		if m.lastThinkLoop != "" {
			loop = m.lastThinkLoop
		}
	}
	return err
}

// ThinkingLoop reports the repeated span when the last Generate cut a
// looping thinking block. The span was streamed to ReasoningFn
// thinkLoopCopies times in a row; callers that keep the trace can collapse
// the copies to one.
func (m *Model) ThinkingLoop() (span string, copies int, ok bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.lastThinkLoopReport == "" {
		return "", 0, false
	}
	return m.lastThinkLoopReport, thinkLoopCopies, true
}
